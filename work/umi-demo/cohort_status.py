"""Join per-recording source quality to the robot feasibility reports actually available."""

import argparse
import csv
import json
from pathlib import Path


def summarize(recordings, runs):
    by_id = {}
    for run in runs:
        report = json.loads((run / "feasibility.json").read_text())
        purpose = report["purpose"]
        if purpose not in {"clearance_rehearsal", "bottle_contact"}:
            raise ValueError("Unknown simulation purpose")
        runs_by_purpose = by_id.setdefault(report["source_recording"], {})
        if purpose in runs_by_purpose:
            raise ValueError("Select one placement per recording and purpose")
        runs_by_purpose[purpose] = report
    with recordings.open() as f:
        rows = list(csv.DictReader(f))
    unknown = by_id.keys() - {r["session"] for r in rows}
    if unknown:
        raise ValueError("Run is outside the cohort: " + str(unknown))
    for r in rows:

        def status(purpose):
            sim = by_id.get(r["session"], {}).get(purpose)
            if r["filter_status"] == "error":
                return "source input error"
            if sim is None:
                return "robot feasibility untested"
            if "entire_path_passes_sim_screen" not in sim:
                return "IK only"
            if sim["entire_path_passes_sim_screen"]:
                return "passes simulated motion checks"
            return "simulation flags for review"

        yield dict(
            session=r["session"],
            source_filter=r["filter_status"],
            source_quality=r["quality_tier"],
            task_hint=r["task_hint"],
            pose_samples_kept=r["kept"],
            pose_samples_interpolated=r["interpolated"],
            pose_samples_withheld=r["withheld_for_review"],
            joined_sensor_timeline=r["timeline_exported"],
            bottle_contact_motion_screen=status("bottle_contact"),
            clearance_motion_screen=status("clearance_rehearsal"),
            hardware_replay="untested",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", required=True, type=Path)
    p.add_argument("--run", type=Path, action="append", default=[])
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows = list(summarize(args.recordings, args.run))
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
