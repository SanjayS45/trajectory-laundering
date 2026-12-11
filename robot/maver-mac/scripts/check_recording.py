"""No hardware. Compare an anchored take with saved robot telemetry and bottle localization."""
import argparse
import json
from pathlib import Path

from maver_mac import PROJECT_ROOT

RUNS = PROJECT_ROOT / "runs"


def load_snapshot(control, bottle):
    from hexfellow_deploy.robot.joints import LIFT
    with control.open() as stream:
        last = None
        for line in stream:
            if line.strip():
                last = json.loads(line)
    if not last:
        raise ValueError("Empty control log")
    joints = last["measured"]["joint_positions"]
    location = json.loads(bottle.read_text())
    if location.get("problems") or not abs(joints[LIFT]-location["lift_m"]) <= .005:
        raise ValueError("Bad localization or inconsistent lift in the saved files")
    return joints, location


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--bottle", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true", help="also compare the original offline rest seed")
    args = parser.parse_args()
    if (RUNS / "current_session.json").exists():
        parser.error("End the active session first")
    from maver_mac import anchor, replay, source_filter
    from hexfellow_deploy.robot.joints import LIFT
    joints, location = load_snapshot(args.control, args.bottle)
    traj = replay.Trajectory.load(args.trajectory)
    if Path(traj.meta["session_dir"]).name != source_filter.BOTTLE_SESSION:
        parser.error("Contact windows apply only to UMI005 session 2")
    if not anchor.has_contacts(traj):
        parser.error("Trajectory lacks the bottle contact windows")
    try:
        source_filter.require_filtered(traj, anchored=True)
        source = "full source passed"
    except ValueError as exc:
        source = f"blocked: {exc}"
    placement = anchor.Placement(tuple(location["cap_m"]), hold_below_cap_m=.09)
    mount = anchor.RobotMount(pad_z_m=.005)
    targets, pads = anchor.anchored_targets(traj, placement, mount)
    issues = (replay.check_table(pads, location["table_z_m"]) + replay.check_envelope(targets)
              + replay.check_speeds(targets, traj.rate_hz))
    reach = anchor.Reach()
    result = dict(mode="offline diagnostics only", source=source, trajectory=str(args.trajectory),
                  control=str(args.control), bottle=str(args.bottle), lift_m=joints[LIFT],
                  pad_z_m=.005, hold_below_m=.09, problems=issues,
                  finger_issues=source_filter.finger_issues(traj),
                  clearance_m=anchor.table_clearance(pads, location["table_z_m"]),
                  report=replay.report(traj))
    if args.baseline:
        result["rest_every_25"] = reach.check(targets, every=25)
    reach.seed_measured(joints, joints[LIFT])
    result["measured_every_25"] = reach.check(targets, every=25)
    stride = max(1, round(traj.rate_hz / replay.ARM_HZ))
    result["arm_command_stride"] = stride
    result["measured_arm_rate"] = reach.check(targets, every=stride)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "report"}, indent=2))
    if source.startswith("blocked") or issues or result["finger_issues"] or any(r["unreachable"] for r in result["measured_arm_rate"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
