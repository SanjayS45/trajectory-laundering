"""Offline bridge from the team's MCAP audit to the Mac replay format."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from . import PROJECT_ROOT, replay

QUALITY = PROJECT_ROOT.parents[1] / "bottle-replay/work/bottle-quality"
BOTTLE_SESSION = "UMI005_20261121T223458Z"  # anchor.CONTACT_S is specific to this take
SCHEMA = "bimanual-audit-v1"


def intervals(rows):
    """Separate both hands together at every withheld pose or large timestamp gap."""
    start = None
    previous = None
    for i, row in enumerate(rows):
        ns = int(row["pose_log_time_ns"])
        if previous is not None and ns <= previous:
            raise ValueError("Non-increasing MCAP time")
        valid = all(row[f"{s}_position_status"] in ("observed", "estimated") for s in replay.SIDES)
        if start is not None and (not valid or ns - previous > 100_000_000):
            yield start, i
            start = None
        if start is None and valid:
            start = i
        previous = ns
    if start is not None:
        yield start, len(rows)


def load_candidates(path):
    # Keep the same orientation, encoder age and gap policy as the dataset audit.
    from retarget_inputs import read_timeline
    t, hands = read_timeline(path)
    with path.open() as f:
        ns = np.array([int(row["pose_log_time_ns"]) for row in csv.DictReader(f)], dtype=np.int64)
    if not np.allclose((ns-ns[0])*1e-9, t-t[0], atol=1e-8, rtol=0):
        raise ValueError("MCAP and timeline clocks disagree")
    return {s: np.column_stack((ns*1e-9, h.xyz, h.quat)) for s, h in hands.items()}


def prepare(session_dir, out, slowdown=10., rate_hz=50.):
    """Create a new audit. Incomplete takes only produce individual offline previews."""
    session, out = Path(session_dir).resolve(), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Choose a new output directory. Refusing to mix results in {out}")
    out.mkdir(parents=True, exist_ok=True)
    if not (QUALITY / "filter_recordings.py").is_file():
        raise ValueError(f"Missing team filter at {QUALITY}. Use the full repository checkout.")
    if str(QUALITY) not in sys.path:
        sys.path.insert(0, str(QUALITY))
    from filter_recordings import process
    rec = replay.read_recording(session)
    info = rec["info"] or {}
    audit = process([Path(f) for f in rec["chunks"]], info["headset"], info["session"],
                    out, QUALITY / "evidence")
    decision = dict(session=audit["session"], full_source="blocked", samples=audit["hand_samples"],
                    review=[e for e in audit["events"] if e["decision"] == "review"],
                    audit=audit["retarget_input"], intervals=[])
    if audit["timeline_exported"]:
        with (out / "timeline.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for number, (a, b) in enumerate(intervals(rows), 1):
            whole = (a == 0 and b == len(rows) == audit["paired_timestamps"]
                     and audit["retarget_input"]["status"] == "passed" and not decision["review"])
            dest = out if whole else out / f"preview_{number:02d}"
            dest.mkdir(exist_ok=True)
            timeline = dest / "timeline.csv"
            if not whole:
                with timeline.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows[a:b])
            candidate = dict(poses=b-a, status="blocked", start_s=float(rows[a]["seconds_from_first_pose"]),
                             end_s=float(rows[b-1]["seconds_from_first_pose"]))
            decision["intervals"].append(candidate)
            try:
                vetted = load_candidates(timeline)
                traj = replay.resample(rec, session, slowdown, rate_hz, vetted=vetted)
                traj.meta["source_filter"] = dict(schema=SCHEMA, session=audit["session"],
                                                 full=whole, poses=b-a, samples=audit["hand_samples"])
                report = replay.report(traj)
                (dest / "report.json").write_text(json.dumps(dict(meta=traj.meta, report=report),
                                                              indent=2, allow_nan=False))
            except ValueError as error:
                candidate["reason"] = str(error)
                continue
            file = dest / "trajectory.npz"
            traj.save(file)
            candidate.update(status="full" if whole else "offline_preview", file=str(file.relative_to(out)))
            if whole:
                decision["full_source"] = "passed"
    (out / "decision.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    return decision


def check_prepared_source(directory, expected_session=None):
    """Read the source decisions before opening any device or queuing a job."""
    directory = Path(directory)
    decision = json.loads((directory / "decision.json").read_text())
    reason = "Full replay blocked"
    segments = directory / "segments.csv"
    if not segments.is_file():
        raise ValueError(f"{reason}: missing segment audit. No job queued.")
    counts = {"kept": 0, "interpolated": 0, "withheld_for_review": 0}
    last = {}
    gaps = []
    with segments.open(newline="") as stream:
        for row in csv.DictReader(stream):
            hand, action = row["hand"], row["filter_action"]
            start, end = float(row["first_sample_s"]), float(row["last_sample_s"])
            count = int(row["samples"])
            if (hand not in replay.SIDES or action not in counts or count <= 0
                    or not np.isfinite([start, end]).all() or start < 0 or end < start
                    or start <= last.get(hand, -1)):
                raise ValueError(f"{reason}: invalid segment audit. No job queued.")
            last[hand] = end
            counts[action] += count
            if action == "withheld_for_review":
                gaps.append(f"{hand} {start:.3f}–{end:.3f} s ({count} withheld samples)")
    if gaps:
        raise ValueError(f"{reason}: " + "; ".join(gaps) + ". No job queued.")
    totals = dict(observed=counts["kept"], estimated=counts["interpolated"], review=0)
    if (decision.get("full_source") != "passed" or decision.get("review") != []
            or decision.get("samples") != totals or set(last) != set(replay.SIDES)
            or not decision.get("session")
            or (expected_session is not None and decision["session"] != expected_session)):
        raise ValueError(f"{reason}: incomplete or inconsistent source audit. No job queued.")


def require_filtered(traj, *, anchored=False):
    """Check source eligibility only. Geometry, joint state and startup checks still apply."""
    audit = traj.meta.get("source_filter", {})
    if audit.get("schema") != SCHEMA or audit.get("full") is not True or audit.get("samples", {}).get("review") != 0:
        raise ValueError("Unfiltered take or offline preview. Prepare a complete recording without unresolved gaps.")
    if anchored and audit.get("session") != BOTTLE_SESSION:
        raise ValueError("The bottle contact windows have not been calibrated for this recording.")
    for clock in (traj.t_rec, traj.t_replay):
        if len(clock) < 2 or not np.isfinite(clock).all() or (np.diff(clock) <= 0).any():
            raise ValueError("Invalid replay clock")
    if (not np.allclose(np.diff(traj.t_replay), 1 / traj.rate_hz, rtol=0, atol=1e-5)
            or not np.allclose(np.diff(traj.t_rec)*traj.meta["slowdown"], np.diff(traj.t_replay), atol=1e-5)):
        raise ValueError("Nonuniform replay or source clock")
    for side in replay.SIDES:
        for field in (traj.pos, traj.quat, traj.opening, traj.shear):
            if len(field[side]) != len(traj.t_rec) or not np.isfinite(field[side]).all():
                raise ValueError(f"Invalid {side} samples")
        if (abs(np.linalg.norm(traj.quat[side], axis=1)-1) > .01).any():
            raise ValueError(f"Invalid {side} orientation")


def finger_issues(traj, start_at=0., duration=None):
    """Use raw per-finger targets. A rounded percentage can hide a single violation."""
    i, j = traj.window(start_at, duration)
    issues = []
    for side in replay.SIDES:
        opening = traj.opening[side][i:j]
        shear = traj.shear[side][i:j]
        if ((opening < replay.OPENING_RANGE[0]) | (opening > replay.OPENING_RANGE[1])).any():
            issues.append(f"{side} jaw opening outside driver range")
        if (np.abs(shear) > replay.OPENING_RANGE[1] - np.abs(np.clip(opening, *replay.OPENING_RANGE))).any():
            issues.append(f"{side} shear would be clipped")
        speeds = np.abs(np.diff(np.stack([opening+shear, opening-shear]), axis=1))*traj.rate_hz
        if (speeds > replay.FINGER_LIMIT_DEG_S).any():
            issues.append(f"{side} finger speed above {replay.FINGER_LIMIT_DEG_S:g} deg/s")
    return issues
