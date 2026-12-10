"""Look for a short passing interval in a full exported recording with inconclusive whole-path checks."""

import argparse
import csv
import gzip
import json
from bisect import bisect_left
from pathlib import Path
from tempfile import TemporaryDirectory

from check_clips import check, init, FIXTURE


def local_probe(session, timeline, out):
    opener = gzip.open if timeline.suffix == ".gz" else open
    with opener(timeline, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    times = [float(r["seconds_from_first_pose"]) for r in rows]
    if len(times) < 2:
        raise ValueError("No motion")
    directory = out / session
    directory.mkdir(parents=True, exist_ok=True)
    best = None
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        dst = tmp / "timeline.csv"
        length = min(1.0, times[-1] - times[0])
        for fraction in (0.5, 0.15, 0.85, 0.3, 0.7, 0.02, 0.98):
            start = times[0] + (times[-1] - times[0] - length) * fraction
            i = bisect_left(times, start)
            j = bisect_left(times, start + length)
            window = rows[i : min(j + 1, len(rows))]
            if len(window) < 2:
                continue
            with dst.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(window)
            (tmp / "source.json").write_text(
                json.dumps(
                    dict(
                        session=session,
                        start_s=times[i],
                        end_s=float(window[-1]["seconds_from_first_pose"]),
                    )
                )
            )
            record = check(dst)
            if best is None or int(record["longest_passing_waypoints"] or 0) > int(
                best["longest_passing_waypoints"] or 0
            ):
                best = record
            if record["clip_test"] == "has_kinematic_clip":
                break
    if best is None:
        raise ValueError("No valid window")
    tmp = directory / "clip-ik.tmp"
    tmp.write_text(json.dumps(best))
    tmp.replace(directory / "clip-ik.json")
    return best["clip_test"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session")
    p.add_argument("timeline", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hunter-dir", type=Path, required=True)
    p.add_argument("--fixture", type=Path, default=FIXTURE)
    args = p.parse_args()
    init(args.hunter_dir, args.fixture)
    print(local_probe(args.session, args.timeline, args.out))
