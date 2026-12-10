"""Test short source windows on the mounted HexFellow and retain a positive IK witness."""

import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from kinematic_screen import KinematicScreen
from retarget_inputs import read_timeline

FIXTURE = Path(__file__).resolve().parents[2] / "outputs/UMI mounted demo/fixture.json"
# A rigid translation applies to both hands together. Each example is independent of lab registration.
PLACEMENTS = [
    (0.0, 0.0, 0.0),
    (-0.08, 0.08, 0.05),
    (-0.08, -0.08, 0.05),
    (0.04, 0.12, -0.05),
    (0.04, -0.12, -0.05),
]


def init(hunter_dir, fixture):
    global screen
    screen = KinematicScreen(hunter_dir, fixture)


def check(path):
    meta = json.loads((path.parent / "source.json").read_text())
    session = meta["session"]
    record = dict(
        session=session,
        source_start_s=meta["start_s"],
        source_end_s=meta["end_s"],
        clip_test="review_source_window",
        reason="",
        attempts=0,
        reference_fixture_sha256=screen.fixture_sha256,
        placement_dx_m="",
        placement_dy_m="",
        placement_dz_m="",
        tested_waypoints="",
        longest_passing_waypoints="",
        passing_start_s="",
        passing_end_s="",
    )
    try:
        timeline = read_timeline(path)
    except ValueError as exc:
        record["reason"] = str(exc)
        return record
    best = -1
    for i, shift in enumerate(PLACEMENTS, 1):
        result = screen.check(path, timeline, translation_m=shift)
        count = int(result["reference_longest_usable_waypoints"])
        record["attempts"] = i
        if count > best:
            best = count
            record.update(
                placement_dx_m=shift[0],
                placement_dy_m=shift[1],
                placement_dz_m=shift[2],
                tested_waypoints=result["reference_waypoints"],
                longest_passing_waypoints=count,
                passing_start_s=result["reference_clip_start_s"],
                passing_end_s=result["reference_clip_end_s"],
            )
        if count == result["reference_waypoints"]:
            break
    record["clip_test"] = (
        "has_kinematic_clip" if best >= 2 else "review_tested_placements"
    )
    record["reason"] = (
        "Both arms and jaws passed at consecutive waypoints"
        if best >= 2
        else "No consecutive pair passed in the sampled window at the tested placements"
    )
    return record


def checkpoint(path):
    dest = path.parent / "clip-ik.json"
    record = check(path)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(dest)
    return record["clip_test"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clips", type=Path)
    p.add_argument("--hunter-dir", type=Path, required=True)
    p.add_argument("--fixture", type=Path, default=FIXTURE)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    paths = sorted(args.clips.glob("UMI*/timeline.csv"))
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init,
        initargs=(args.hunter_dir, args.fixture),
    ) as pool:
        for path, status in zip(paths, pool.map(checkpoint, paths)):
            print(path.parent.name, status, flush=True)
