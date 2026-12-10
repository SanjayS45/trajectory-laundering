"""Batch filter the two hand poses in C106a UMI MCAP sessions."""

import argparse
import csv
import json
from itertools import groupby
import re
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
from mcap.reader import NonSeekingReader

from full_task import POSE_FIELDS, SIDES, join_poses, read_streams
from pose_filter import filter_hand
from retarget_inputs import check_timeline

STAMP = r"\d{8}T\d{6}Z"
NAME = re.compile(rf"(?:C106a_)?(UMI\d+)_({STAMP})_({STAMP})_data\.mcap", re.I)
DISPOSITION = {
    "observed": "kept",
    "estimated": "interpolated",
    "review": "withheld_for_review",
}
REVIEW_FIELDS = ["session", "hand", "kind", "start_s", "end_s", "reason"]
POSE_HEADER = [
    "log_time_ns",
    "seconds_from_first_pose",
    "hand",
    "locked",
    "position_status",
    "filter_action",
    *[f"{prefix}_{k}_m" for prefix in ("raw", "candidate") for k in "xyz"],
    *[f"raw_q{i}" for i in range(4)],
]


def discover(inputs):
    sessions = defaultdict(lambda: defaultdict(list))
    for source in inputs:
        if not source.exists():
            raise ValueError(f"Input does not exist: {source}")
        paths = source.rglob("*.mcap") if source.is_dir() else [source]
        for path in paths:
            name = path.name
            if name == "data.mcap" and len(path.parts) >= 4:
                name = "_".join(path.parts[-4:])
            match = NAME.fullmatch(name)
            if match:
                device, session, chunk = match.groups()
                group = sessions[(device.upper(), session)][chunk]
                if path.resolve() not in group:
                    group.append(path.resolve())
            elif source.is_file():
                raise ValueError(
                    f"Expected a UMI download filename or a UMI/session/chunk/data.mcap path: {path}"
                )
    if not sessions:
        raise ValueError("No C106a UMI MCAP chunks found")
    return sessions


def read_poses(paths, device, session):
    rows = []
    markers = set()
    for path in paths:
        before = len(rows)
        topics = ["/tracking/poses", "/session/info", "/session/events"]
        with path.open("rb") as source:
            reader = NonSeekingReader(source, validate_crcs=True)
            for _, channel, message in reader.iter_messages(
                topics=topics, log_time_order=False
            ):
                data = json.loads(message.data)
                if channel.topic == "/session/events":
                    markers.add(data.get("type"))
                elif channel.topic == "/session/info":
                    if data["headset"] != device or data["session"] != session:
                        raise ValueError(
                            f"Session identity disagrees with path: {path.name}"
                        )
                else:
                    if data["frame_id"] != "floor":
                        raise ValueError(f"Unsupported pose frame {data['frame_id']}")
                    if rows and message.log_time <= rows[-1][0]:
                        raise ValueError(
                            f"Overlapping or nonmonotonic timestamps at {message.log_time}"
                        )
                    rows.append((message.log_time, data))
        if len(rows) == before:
            raise ValueError(f"No tracking poses in {path}")
    ns = np.array([stamp for stamp, _ in rows], dtype=np.int64)
    return rows, ns, markers


def camera_tracks(path, origin):
    tracks = defaultdict(list)
    if not path.exists():
        return tracks
    grouped = defaultdict(list)
    with path.open() as source:
        for row in csv.DictReader(source):
            grouped[row["hand"], row["track"]].append(
                (
                    (int(row["log_time_ns"]) - origin) / 1e9,
                    float(row["relative_x_px"]),
                    float(row["relative_y_px"]),
                    float(row["match_score"]),
                )
            )
    for (side, _), samples in grouped.items():
        values = np.array(samples)
        if (
            side not in SIDES
            or not np.isfinite(values).all()
            or np.any(np.diff(values[:, 0]) <= 0)
        ):
            raise ValueError(f"Invalid camera observations in {path}")
        tracks[side].append((values[:, 0], values[:, 1:3], values[:, 3]))
    return tracks


def write_csv(path, header, rows):
    with path.open("w", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(header)
        writer.writerows(rows)


def write_poses(path, ns, t, filtered):
    def samples():
        for i, stamp in enumerate(ns):
            for side in SIDES:
                raw, xyz, state, _ = filtered[side]
                yield [
                    int(stamp),
                    f"{t[i]:.9f}",
                    side,
                    bool(raw["locked"][i]),
                    state[i],
                    DISPOSITION[state[i]],
                    *raw["position"][i],
                    *[v if np.isfinite(v) else "" for v in xyz[i]],
                    *raw["quaternion"][i],
                ]

    write_csv(path, POSE_HEADER, samples())


def write_segments(path, t, filtered):
    """Each range includes its first and last recorded sample, separately per hand."""

    def segments():
        for side, (_, _, state, _) in filtered.items():
            index = 0
            for label, same in groupby(state):
                size = sum(1 for _ in same)
                last = index + size - 1
                yield [
                    side,
                    f"{t[index]:.9f}",
                    f"{t[last]:.9f}",
                    size,
                    DISPOSITION[label],
                ]
                index = last + 1

    write_csv(
        path,
        ["hand", "first_sample_s", "last_sample_s", "samples", "filter_action"],
        segments(),
    )


def process(paths, device, session, dest, evidence):
    rows, ns, markers = read_poses(paths, device, session)
    origin = int(ns[0])
    t = (ns - origin) * 1e-9
    name = f"{device}_{session}"
    tracks = camera_tracks(evidence / f"{name}.csv", origin)
    filtered = {side: filter_hand(t, rows, side, tracks[side]) for side in SIDES}
    write_poses(dest / "poses.csv", ns, t, filtered)
    write_segments(dest / "segments.csv", t, filtered)
    events = []
    for side, (_, _, _, issues) in filtered.items():
        for event in issues:
            a, b = event["start"], event["end"]
            events.append(
                dict(
                    session=name,
                    hand=side,
                    kind=event["kind"],
                    decision=event["decision"],
                    reason=event["reason"],
                    estimated_samples=event["estimated_samples"],
                    start_s=float(t[a]),
                    end_s=float(t[b]),
                    start_ns=int(ns[a]),
                    end_ns=int(ns[b]),
                )
            )
    for marker, time in (("start", 0.0), ("stop", float(t[-1]))):
        if marker not in markers:
            events.append(
                dict(
                    session=name,
                    hand="both",
                    kind="recording_coverage",
                    decision="review",
                    start_s=time,
                    end_s=time,
                    reason=f"missing_session_{marker}_marker",
                )
            )
    timeline = False
    try:
        transforms, sensors = read_streams(paths)
        with (dest / "poses.csv").open() as source:
            joined = join_poses(csv.DictReader(source), transforms, sensors)
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        events.append(
            dict(
                session=name,
                hand="both",
                kind="sensor_alignment",
                decision="review",
                start_s=0.0,
                end_s=float(t[-1]),
                reason=f"Cannot join sensors/frames: {exc}",
            )
        )
    else:
        header = [
            "pose_log_time_ns",
            "seconds_from_first_pose",
            *[f"{side}_{field}" for side in SIDES for field in POSE_FIELDS],
        ]
        write_csv(dest / "timeline.csv", header, joined)
        timeline = True
    events.sort(key=lambda event: (event["start_s"], event["hand"]))
    stats = {
        label: sum(
            int(np.count_nonzero(result[2] == label)) for result in filtered.values()
        )
        for label in ("observed", "estimated", "review")
    }
    report = dict(
        session=name,
        source_files=[str(p) for p in paths],
        time_origin_ns=origin,
        duration_s=float(t[-1]),
        paired_timestamps=len(rows),
        hand_samples=stats,
        repaired_intervals=sum(e["decision"] == "repaired" for e in events),
        review_events=sum(e["decision"] == "review" for e in events),
        timeline_exported=timeline,
        retarget_input=check_timeline(dest / "timeline.csv") if timeline else
            {"status": "blocked", "reason": "No joined pose and encoder timeline"},
        events=events,
    )
    (dest / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", type=Path, nargs="+", help="Folders or individual UMI chunks"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="Parent directory for a new run"
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        default=Path(__file__).with_name("evidence"),
        help="Directory of optional independent per-session image tracks",
    )
    args = parser.parse_args()
    try:
        sessions = discover(args.inputs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=args.out))
    summary, reviews = [], []
    for (device, session), chunks in sorted(sessions.items()):
        name = f"{device}_{session}"
        try:
            if any(len(paths) != 1 for paths in chunks.values()):
                raise ValueError(
                    "Multiple source files identify the same chunk; select one copy"
                )
            paths = [chunks[chunk][0] for chunk in sorted(chunks)]
            with TemporaryDirectory(dir=run) as tmp:
                dest = Path(tmp) / name
                dest.mkdir()
                report = process(paths, device, session, dest, args.evidence)
                dest.rename(run / name)
        except Exception as exc:
            # A corrupt or unsupported recording must remain visible without aborting its neighbors.
            reason = f"{type(exc).__name__}: {exc}"
            summary.append(dict(session=name, status="error", reason=reason))
            reviews.append(
                dict(
                    session=name,
                    hand="both",
                    kind="input_error",
                    start_s="",
                    end_s="",
                    reason=reason,
                )
            )
            continue
        summary.append(
            {k: v for k, v in report.items() if k not in ("events", "source_files")}
            | {"status": "processed"}
        )
        reviews.extend(e for e in report["events"] if e["decision"] == "review")
    write_csv(
        run / "review.csv",
        REVIEW_FIELDS,
        ([e[k] for k in REVIEW_FIELDS] for e in reviews),
    )
    video_fields = [
        "session",
        "status",
        "duration_s",
        "paired_timestamps",
        *DISPOSITION.values(),
        "repaired_intervals",
        "review_events",
        "timeline_exported",
        "retarget_input_status",
        "retarget_input_reason",
    ]
    video_rows = []
    for result in summary:
        counts = {
            action: result.get("hand_samples", {}).get(state, "")
            for state, action in DISPOSITION.items()
        }
        decision = result.get("retarget_input", {"status": "blocked", "reason": result.get("reason", "")})
        counts.update(retarget_input_status=decision["status"], retarget_input_reason=decision["reason"])
        video_rows.append([(result | counts).get(key, "") for key in video_fields])
    write_csv(run / "per_video.csv", video_fields, video_rows)
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(run.resolve())
    return int(any(s["status"] == "error" for s in summary))


if __name__ == "__main__":
    sys.exit(main())
