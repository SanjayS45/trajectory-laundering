"""Recover candidate bimanual intervals from published per-hand position decisions."""

import argparse
import csv
from pathlib import Path

SIDES = ("left", "right")


def paired_intervals(rows, expected_samples):
    # Both exported hands use the same pose clock; sample indices avoid rounding times.
    ends = dict.fromkeys(SIDES, 0)
    runs = {side: [] for side in SIDES}
    clocks = {}
    for row in rows:
        side = row["hand"]
        first = ends[side]
        count = int(row["samples"])
        last = first + count - 1
        start, stop = float(row["first_sample_s"]), float(row["last_sample_s"])
        if count < 1 or stop < start or (count > 1 and stop == start):
            raise ValueError("Invalid segment")
        for index, stamp in ((first, start), (last, stop)):
            if clocks.setdefault(index, stamp) != stamp:
                raise ValueError("Hands disagree on the recording clock")
        ends[side] = last + 1
        if row["filter_action"] == "withheld_for_review":
            continue
        if row["filter_action"] not in {"kept", "interpolated"}:
            raise ValueError("Unknown filter action")
        if runs[side] and runs[side][-1][1] + 1 == first:
            runs[side][-1] = (runs[side][-1][0], last)
        else:
            runs[side].append((first, last))
    if any(n != expected_samples for n in ends.values()):
        raise ValueError("Segment counts differ from the pose audit")
    left, right = runs["left"], runs["right"]
    i = j = 0
    while i < len(left) and j < len(right):
        lo, hi = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if lo < hi:
            yield clocks[lo], clocks[hi], hi - lo + 1
        le, re = left[i][1], right[j][1]
        if le <= re:
            i += 1
        if re <= le:
            j += 1


def report(cohort, out):
    with (cohort / "recordings.csv").open() as f:
        rows = list(csv.DictReader(f))
    out.mkdir(parents=True, exist_ok=True)
    with (
        (out / "clip-screen.csv").open("w", newline="") as sf,
        (out / "candidate-intervals.csv").open("w", newline="") as cf,
    ):
        summary, clips = (
            csv.writer(sf, lineterminator="\n"),
            csv.writer(cf, lineterminator="\n"),
        )
        summary.writerow(
            ["session", "clip_source_status", "paired_intervals", "longest_s", "reason"]
        )
        clips.writerow(["session", "start_s", "end_s", "paired_samples"])
        for row in rows:
            name = row["session"]
            if row["filter_status"] != "filtered":
                summary.writerow([name, "source_error", "", "", row["error"]])
                continue
            expected = (
                sum(
                    int(row[k]) for k in ("kept", "interpolated", "withheld_for_review")
                )
                // 2
            )
            path = cohort / "sessions" / row["device"] / name / "segments.csv"
            with path.open() as f:
                spans = list(paired_intervals(csv.DictReader(f), expected))
            if row["timeline_exported"] != "True":
                status, reason = (
                    "missing_sensor_join",
                    "No joined wrist and gripper timeline available",
                )
            elif not spans:
                status, reason = (
                    "no_paired_motion",
                    "No consecutive accepted positions for both hands",
                )
            else:
                status = (
                    "full_position_candidate"
                    if spans[0][2] == expected
                    else "partial_position_candidate"
                )
                reason = "Check orientation, jaw measurements and robot reach at the chosen placement"
                for start, stop, n in spans:
                    clips.writerow([name, start, stop, n])
            summary.writerow(
                [
                    name,
                    status,
                    len(spans),
                    round(max((b - a for a, b, _ in spans), default=0), 6),
                    reason,
                ]
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report(args.cohort, args.out)
