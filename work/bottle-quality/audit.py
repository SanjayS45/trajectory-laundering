"""First-stage pose audit of the UMI005 bottle session. Times are relative to its first pose."""

import csv
import json
import os
from pathlib import Path

import numpy as np
from mcap.reader import NonSeekingReader
from visual_check import check as check_opposing_view

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "Bottle motion audit"
SOURCE = Path(os.environ.get("UMI_MCAP_DIR", Path.home() / "Downloads")).expanduser()
SESSION = "20261121T224016Z"
SIDES = ("left", "right")


def read_session():
    paths = sorted(SOURCE.glob("C106a_UMI005_" + SESSION + "_*_data.mcap"))
    assert len(paths) == 2
    rows = []
    for path in paths:
        with path.open("rb") as f:
            reader = NonSeekingReader(f, validate_crcs=True)
            for _, _, msg in reader.iter_messages(
                topics=["/tracking/poses"], log_time_order=False
            ):
                data = json.loads(msg.data)
                if data["frame_id"] != "floor":
                    raise ValueError("Unexpected pose frame")
                rows.append((msg.log_time, data))
    stamps = np.array([stamp for stamp, _ in rows], dtype=np.int64)
    if np.any(np.diff(stamps) <= 0):
        raise ValueError("Non-monotonic pose timestamps across input chunks")
    return rows, stamps, (stamps - stamps[0]) * 1e-9


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(edges[::2], edges[1::2]))


def analyze(t, rows, side):
    observations = [record[side] for _, record in rows]
    p = np.array([[obs[k] for k in "xyz"] for obs in observations])
    q = np.array([obs["q"] for obs in observations])
    lock = np.array([obs["locked"] for obs in observations])
    norm = np.linalg.norm(q, axis=1)
    dt = np.diff(t)
    dp = np.linalg.norm(np.diff(p, axis=0), axis=1)
    angle = np.degrees(
        2
        * np.arccos(
            np.clip(abs(np.sum(q[:-1] * q[1:], axis=1) / (norm[:-1] * norm[1:])), 0, 1)
        )
    )
    valid = (
        lock
        & np.isfinite(p).all(axis=1)
        & np.isfinite(q).all(axis=1)
        & (abs(norm - 1) < 0.01)
    )
    status = np.full(len(t), "observed", dtype=object)
    status[~valid] = "invalid_pose"
    events = []
    for i in np.flatnonzero((dp >= 0.01) & (dp / dt >= 1.0)):
        start = i
        while start > 0 and dp[start - 1] < 1e-9:
            start -= 1
        held = t[i] - t[start]
        restart = i + 1
        if held >= 0.20:
            status[start:restart] = "unresolved_hold"
            kind = "frozen_position_then_jump"
        else:
            status[restart] = "review_step"
            kind = "unexplained_position_step"
        events.append(
            dict(
                side=side,
                kind=kind,
                start=int(start),
                last=int(i),
                restart=int(restart),
                step_cm=float(dp[i] * 100),
                speed=float(dp[i] / dt[i]),
            )
        )
    for start, end in runs(dp < 1e-9):
        if t[end] - t[start] >= 0.20 and not np.any(
            status[start : end + 1] != "observed"
        ):
            status[start : end + 1] = "review_constant"
            events.append(
                dict(
                    side=side,
                    kind="constant_position_review",
                    start=int(start),
                    last=int(end),
                )
            )
    for i in np.flatnonzero((angle >= 8) & (angle / dt >= 600)):
        status[i + 1] = "review_rotation"
        events.append(
            dict(side=side, kind="orientation_step", start=int(i), last=int(i + 1))
        )
    for i in np.flatnonzero(dt > 0.030):
        events.append(
            dict(side=side, kind="timestamp_gap", start=int(i), last=int(i + 1))
        )
        if status[i + 1] == "observed":
            status[i + 1] = "review_time_gap"
    return dict(
        position=p,
        quaternion=q,
        locked=lock,
        status=status,
        events=events,
        angles=angle,
        valid=valid,
    )


def bounded_chord(t, p, a, b):
    """Position along the endpoint chord, eased using the observed entry and exit speeds."""
    delta = p[b] - p[a]
    length = np.linalg.norm(delta)
    duration = t[b] - t[a]
    u = (t[a : b + 1] - t[a]) / duration
    before = np.where((t >= t[a] - 0.055) & (t < t[a]))[0]
    after = np.where((t > t[b]) & (t <= t[b] + 0.055))[0]
    if len(before) < 2 or len(after) < 2 or length < 1e-6:
        raise ValueError("Insufficient boundary evidence")
    v0 = (p[a] - p[before[0]]) / (t[a] - t[before[0]])
    v1 = (p[after[-1]] - p[b]) / (t[after[-1]] - t[b])
    rates = np.maximum(0, np.array([v0 @ delta, v1 @ delta]) * duration / length**2)
    rates *= min(1, 3 / max(np.linalg.norm(rates), 1e-12))
    f = (
        (-2 * u**3 + 3 * u * u)
        + (u**3 - 2 * u * u + u) * rates[0]
        + (u**3 - u * u) * rates[1]
    )
    return p[a] + f[:, None] * delta, f


def heldout(t, p, status):
    trials = []
    # Disjoint approximately 0.30 s windows, checked at pre-set times. Compare against withheld recordings.
    for sec in np.arange(0.1, t[-1] - 0.43, 0.37):
        a = np.searchsorted(t, sec)
        b = np.searchsorted(t, t[a] + 0.295)
        lo = np.searchsorted(t, t[a] - 0.06)
        hi = np.searchsorted(t, t[b] + 0.06)
        if np.any(status[lo:hi] != "observed"):
            continue
        travel = np.linalg.norm(p[b] - p[a])
        if not 0.04 <= travel <= 0.16:
            continue
        estimate, _ = bounded_chord(t, p, a, b)
        errs = np.linalg.norm(estimate[1:-1] - p[a + 1 : b], axis=1)
        trials.append(
            dict(
                start=float(t[a]),
                end=float(t[b]),
                endpoint_separation_cm=float(travel * 100),
                mean_error_mm=float(errs.mean() * 1000),
                max_error_mm=float(errs.max() * 1000),
            )
        )
    return trials


def main():
    rows, ns, t = read_session()
    data = {side: analyze(t, rows, side) for side in SIDES}
    d = data["left"]
    p = d["position"]
    left_events = d["events"]
    event = next(
        e
        for e in left_events
        if e["kind"] == "frozen_position_then_jump" and 23 < t[e["start"]] < 24
    )
    a, b = event["start"], event["restart"]
    trajectory, fraction = bounded_chord(t, p, a, b)
    camera = check_opposing_view(ROOT / "work" / "umi-clip" / SESSION, int(ns[0]))
    relative = camera[:, 1:3] - camera[:, 3:5]
    ends = np.array(
        [
            [np.interp(when, camera[:, 0], relative[:, i]) for i in (0, 1)]
            for when in [t[a], t[b]]
        ]
    )
    chord = ends[1] - ends[0]
    progress = (relative - ends[0]) @ chord / (chord @ chord)
    inside = (camera[:, 0] > t[a]) & (camera[:, 0] < t[b])
    expected = np.interp(camera[inside, 0], t[a : b + 1], fraction)
    discrepancy = abs(progress[inside] - expected)
    print(
        "Opposing view bracket",
        t[a],
        t[b],
        np.round(progress[inside], 3),
        np.round(expected, 3),
    )
    # The independent view supports the timing/order only. Keep candidate separate from measured data.
    if not (
        np.all(np.diff(progress) > 0)
        and camera[:, -1].min() > 0.8
        and discrepancy.max() < 0.20
    ):
        raise ValueError("Timing check failed: keep this interval unresolved")
    valid_benchmarks = {
        side: heldout(t, arm["position"], arm["status"]) for side, arm in data.items()
    }
    for side, arm in data.items():
        xyz = arm["position"].copy()
        status = arm["status"]
        xyz[np.isin(status, ["unresolved_hold", "invalid_pose"])] = np.nan
        if side == "left":
            xyz[a : b + 1] = trajectory
            xyz[a], xyz[b] = p[a], p[b]
            status[a] = "boundary_anchor"
            status[a + 1 : b] = "estimated_review"
        arm["candidate"] = xyz
    OUT.mkdir(parents=True, exist_ok=True)

    def posfields(prefix):
        return [prefix + "_" + k + "_m" for k in "xyz"]

    fields = [
        "log_time_ns",
        "seconds_from_first_pose",
        "hand",
        "locked",
        "position_status",
        "observed_segment_id",
        *posfields("raw"),
        *posfields("candidate"),
        "raw_q0",
        "raw_q1",
        "raw_q2",
        "raw_q3",
    ]
    with (OUT / "bottle-poses.csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(fields)
        segs = {side: np.zeros(len(t), int) for side in SIDES}
        for side, arm in data.items():
            for seg, (s, e) in enumerate(runs(arm["status"] == "observed"), 1):
                segs[side][s:e] = seg
        for i, stamp in enumerate(ns):
            for side, arm in data.items():
                w.writerow(
                    [
                        int(stamp),
                        f"{t[i]:.9f}",
                        side,
                        bool(arm["locked"][i]),
                        arm["status"][i],
                        segs[side][i] or "",
                        *arm["position"][i],
                        *[x if np.isfinite(x) else "" for x in arm["candidate"][i]],
                        *arm["quaternion"][i],
                    ]
                )
    result = {
        "session": SESSION,
        "time_origin_ns": int(ns[0]),
        "paired_samples": len(t),
        "source_files": [
            p.name
            for p in sorted(SOURCE.glob("C106a_UMI005_" + SESSION + "_*_data.mcap"))
        ],
        "duration_s": t[-1],
        "max_sample_interval_ms": np.diff(t).max() * 1000,
        "sides": {},
        "bounded_repair": {
            "start_s": float(t[a]),
            "end_s": float(t[b]),
            "interior_estimated_samples": b - a - 1,
            "opposing_camera_interior_samples": int(inside.sum()),
            "max_progress_discrepancy": float(discrepancy.max()),
        },
        "heldout_position_windows": valid_benchmarks,
    }
    for side, arm in data.items():
        events = []
        for e in sorted(arm["events"], key=lambda v: v["start"]):
            row = {k: v for k, v in e.items() if k not in ("start", "last", "restart")}
            row.update(start_s=t[e["start"]], end_s=t[e.get("restart", e["last"])])
            events.append(row)
        result["sides"][side] = {
            "events": events,
            "invalid_poses": int((~arm["valid"]).sum()),
            "max_orientation_step_deg": float(arm["angles"].max()),
        }
    result["bounded_repair"]["camera_check"] = [
        {
            "seconds_from_first_pose": float(when),
            "image_plane_progress": float(image_progress),
            "estimated_pose_progress": float(pose_progress),
        }
        for when, image_progress, pose_progress in zip(
            camera[inside, 0], progress[inside], expected
        )
    ]
    result["scope"] = (
        "Pilot on one UMI005 session. A repair candidate is an estimate of position only."
    )
    result["screening_rules"] = {
        "position_step": "at least 1 cm in one sample and an implied speed of at least 1 m/s",
        "constant_position": "successive steps smaller than 1e-9 m for at least 0.20 s",
        "rotation_step": "at least 8 degrees in one sample and at least 600 degrees/s",
        "time_gap": "more than 0.030 s between successive poses",
        "pose_validity": "locked tracking, finite position and quaternion, quaternion norm within 0.01 of one",
    }
    (OUT / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    return t, data, result


if __name__ == "__main__":
    main()
