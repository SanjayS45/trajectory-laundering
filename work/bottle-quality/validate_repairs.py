"""Hide observed UMI positions in a batch export and compare automatic repairs to them."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pose_filter import filter_hand


def evaluate(batch, session=None):
    results = defaultdict(list)
    for path in sorted(batch.glob("*/poses.csv")):
        if session and path.parent.name != session:
            continue
        sides = defaultdict(list)
        with path.open() as source:
            for row in csv.DictReader(source):
                sides[row["hand"]].append(row)
        for side, stream in sides.items():
            # Nonoverlapping 0.4-second windows at the usual 90 Hz logger rate.
            for start in range(0, len(stream) - 39, 40):
                window = stream[start : start + 40]
                if any(r["position_status"] != "observed" for r in window):
                    continue
                t = np.array([float(r["seconds_from_first_pose"]) for r in window])
                if np.diff(t).max() > 0.030:
                    continue
                xyz = np.array(
                    [[float(r[f"raw_{axis}_m"]) for axis in "xyz"] for r in window]
                )
                for kind, end in (
                    ("isolated_spike", 17),
                    ("frozen_position_then_jump", 23),
                ):
                    raw = xyz.copy()
                    if kind == "isolated_spike":
                        raw[16] += [0, 0.06, 0]
                    else:
                        raw[16:end] = raw[15]
                    distance = np.linalg.norm(raw[end] - raw[end - 1])
                    if distance < 0.01 or distance / (t[end] - t[end - 1]) < 1.0:
                        continue
                    records = [
                        (
                            i,
                            {
                                side: dict(
                                    zip("xyz", point),
                                    locked=True,
                                    q=[float(row[f"raw_q{k}"]) for k in range(4)],
                                )
                            },
                        )
                        for i, (point, row) in enumerate(zip(raw, window))
                    ]
                    _, clean, state, _ = filter_hand(t, records, side)
                    selected = state[16:end]
                    if (selected == "estimated").all():
                        err = (
                            np.linalg.norm(clean[16:end] - xyz[16:end], axis=1).max()
                            * 1000
                        )
                        results[kind].append(("repaired", float(err)))
                    elif (selected == "review").any():
                        results[kind].append(("review", None))
                    else:
                        results[kind].append(("missed", None))
    summary = {}
    for kind, trials in results.items():
        summary[kind] = {
            status: sum(state == status for state, _ in trials)
            for status in ("repaired", "review", "missed")
        }
        errors = [error for _, error in trials if error is not None]
        if errors:
            summary[kind].update(
                median_window_max_error_mm=float(np.median(errors)),
                worst_sample_error_mm=max(errors),
            )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument(
        "--session", help="Evaluate one recording, for example a held-out session"
    )
    args = parser.parse_args()
    print(json.dumps(evaluate(args.batch, args.session), indent=2))
