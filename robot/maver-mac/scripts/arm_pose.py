"""Save the arms' poses and move them back later ("reset" the arms). Needs a running api session:
    .venv/bin/maver-mac robot api -i YOUR_INTERFACE --execute --confirm-onsite-ready

    .venv/bin/python scripts/arm_pose.py list                         # saved poses (and where they are stored)
    .venv/bin/python scripts/arm_pose.py save rest                    # remember where both hands are now
    .venv/bin/python scripts/arm_pose.py go rest                      # move both hands back there
    .venv/bin/python scripts/arm_pose.py go --replay-start latest     # back to where the last replay started
    .venv/bin/python scripts/arm_pose.py go --replay-start runs/replay_20261209_213156 --side right

Moves go in a straight line at 0.05 m/s and 11 deg/s by default (both hands arrive together). It prints the move and
waits for you to type `go` first. Ctrl-C while moving sends HOLD. Standard library only: safe to start while a
session runs (no heavy imports).
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maver_mac.api import MaverClient, MaverError  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs"
POSES = RUNS / "arm_poses.json"
SIDES = ("left", "right")
MAX_SPEED_M_S = 0.1          # the API's default cap; this script never goes faster


def load_poses():
    return json.loads(POSES.read_text()) if POSES.exists() else {}


def replay_start(run):
    """Both hands' measured poses at the start of a replay run (first logged row with a full tcp)."""
    if run == "latest":
        runs = sorted(RUNS.glob("replay_2*/replay.jsonl"))
        if not runs:
            sys.exit(f"no replay runs under {RUNS}")
        path = runs[-1]
    else:
        path = Path(run)
        path = path / "replay.jsonl" if path.is_dir() else path
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            tcp = row.get("tcp_pose") or row.get("tcp")
            if tcp and all(s in tcp for s in SIDES):
                # replay.jsonl stores positions only: keep the current orientation
                return {s: (tcp[s] if isinstance(tcp[s], dict) else dict(position_m=tcp[s])) for s in SIDES}, path
    sys.exit(f"{path}: no hand poses logged")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    s = sub.add_parser("save")
    s.add_argument("name")
    g = sub.add_parser("go")
    g.add_argument("name", nargs="?")
    g.add_argument("--replay-start", metavar="RUN", help="'latest' or a runs/replay_<time> folder")
    g.add_argument("--side", choices=SIDES, help="move only this hand (default both)")
    g.add_argument("--speed", type=float, default=0.05, help="hand speed, m/s (max 0.1)")
    g.add_argument("--yes", action="store_true", help="skip typing `go`")
    args = p.parse_args()

    if args.cmd == "list":
        poses = load_poses()
        print(f"{POSES}:" if poses else f"no saved poses yet ({POSES})")
        for name, pose in poses.items():
            print(f"  {name:12s} " + "  ".join(f"{side} {[round(v, 3) for v in pose[side]['position_m']]}"
                                                for side in SIDES))
        return

    try:
        robot = MaverClient()
        current = robot.tcp()
    except MaverError as error:
        sys.exit(f"no running session: {error}")

    if args.cmd == "save":
        poses = load_poses()
        poses[args.name] = {side: current[side] for side in SIDES}
        POSES.parent.mkdir(parents=True, exist_ok=True)
        POSES.write_text(json.dumps(poses, indent=2) + "\n")
        print(f"saved '{args.name}' to {POSES}")
        return

    if bool(args.name) == bool(args.replay_start):
        sys.exit("give a saved pose name or --replay-start (one of them)")
    if not 0 < args.speed <= MAX_SPEED_M_S:
        sys.exit(f"--speed must be > 0 and <= {MAX_SPEED_M_S} m/s")
    if args.replay_start:
        target, source = replay_start(args.replay_start)
        print(f"replay start from {source}")
    else:
        poses = load_poses()
        if args.name not in poses:
            sys.exit(f"no saved pose '{args.name}' (have: {', '.join(poses) or 'none'})")
        target = poses[args.name]
    sides = (args.side,) if args.side else SIDES
    body = {}
    for side in sides:
        pose = dict(position_m=[float(v) for v in target[side]["position_m"]])
        if "quaternion_xyzw" in target[side]:
            pose["quaternion_xyzw"] = [float(v) for v in target[side]["quaternion_xyzw"]]
        body[side] = pose
        d = [b - a for a, b in zip(current[side]["position_m"], pose["position_m"])]
        print(f"  {side:5s} hand moves {math.hypot(*d) * 100:.1f} cm: "
              f"dx {d[0] * 100:+.1f}, dy {d[1] * 100:+.1f}, dz {d[2] * 100:+.1f} cm"
              + ("" if "quaternion_xyzw" in pose else " (orientation unchanged)"))
    if not args.yes and input("Clear the path, hand on the E-stop. Type go to move: ").strip() != "go":
        sys.exit("cancelled; nothing moved")
    try:
        robot.move_to(**body, speed_m_s=args.speed, speed_rad_s=0.2, timeout_s=60.)
        print("arrived")
    except KeyboardInterrupt:
        robot.hold()
        sys.exit("stopped: HOLD sent")
    except MaverError as error:
        try:
            robot.hold()
        finally:
            sys.exit(f"move stopped: {error} (HOLD sent)")


if __name__ == "__main__":
    main()
