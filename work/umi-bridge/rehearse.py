"""Check all saved waypoints and exercise Zi's arm controller with Raj's software grippers."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from bridge import JOINTS, LIFT, Plan, ReplayBridge, driver_limits, rate_limited_intervals
from driver_package import load_driver
from hexfellow_deploy.control.executor import PoseExecutor
from hexfellow_deploy.manual_tcp import ManualTCPControl
from hexfellow_deploy.robot.assembly import load_assembly
from hexfellow_deploy.robot.kinematics import Kinematics

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "work/hexfellow-deploy-106"
DEFAULT_RUN = ROOT / "outputs/Recorded cap alignment/late-mid"


def robot_kinematics():
    return Kinematics(DEPLOY / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
                      load_assembly(DEPLOY / "configs/hardware/lab_robot/assembly.yaml"))


def audit(plan, kin, hands, safety, out):
    counts = Counter()
    clipped = 0
    rate_flags = rate_limited_intervals(plan, hands.pair)
    with (out / "waypoints.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["waypoint", "recording_s", "replay_s", "left_open_deg", "left_shear_deg",
                         "right_open_deg", "right_shear_deg", "driver_limits", "interval_over_finger_speed"])
        for i, (q, grip) in enumerate(zip(plan.joints, plan.grip)):
            plan.action(kin, q)
            flags = driver_limits(grip, hands.pair, safety)
            counts.update(flags)
            clipped += bool(flags)
            writer.writerow([i, plan.recording_time[i], plan.time[i], *grip.flat, "|".join(flags), int(rate_flags[i])])
    return dict(waypoints=len(plan.time), waypoints_limited=clipped, by_driver_limit=dict(counts),
                intervals_over_finger_speed=int(rate_flags.sum()),
                track_limits_deg_s=[g.planner.rate_dps() for g in hands.pair.hands()])


class BenchArms:
    """Ideal joint-position feedback for a controller/driver wiring test."""
    def __init__(self, plan):
        self.period = .01
        self.executor = PoseExecutor(robot_kinematics(), dt=self.period,
                                     controller_config=DEPLOY / "configs/hardware/lab_robot/controller.yaml")
        self.manual = ManualTCPControl(self.executor, self.period)
        self.q = dict(zip(JOINTS, plan.joints[0]))
        self.q[LIFT] = plan.lift
        self.v = dict.fromkeys(self.q, 0.)
        self.stamp = time.monotonic()
        self.executor.ik.initialize_reference(self.feedback(), stationary_reference=True)

    def feedback(self):
        return dict(timestamp_s=self.stamp, joint_positions=self.q, joint_velocities=self.v,
                    gripper_state=dict(left="absent", right="absent"))

    def tick(self, measured):
        self.manual.step(measured, time.monotonic())
        command, _ = self.executor.tick(measured)
        if command["gripper_open"] != {"left": None, "right": None}:
            raise RuntimeError("Stock gripper commands unexpectedly became active")
        nxt = dict(command["joint_positions"])
        self.v = {k: (nxt[k] - self.q[k]) / self.period for k in self.q}
        self.q = nxt
        self.stamp = time.monotonic()


def exercise(plan, kin, hands, safety, duration):
    arms = BenchArms(plan)
    bridge = ReplayBridge(plan, kin, arms.manual, hands, safety)
    hands.connect()
    hands.startup(jaws_empty=True)  # caller creates only simulated boards
    arms.stamp = time.monotonic()
    measured = arms.feedback()
    bridge.begin(measured)
    ticks = 0
    max_travel = 0.
    feedback_start = hands.measured_grip()
    max_grip_travel = 0.
    next_target = time.monotonic()
    elapsed = 0.
    try:
        while True:
            started = time.monotonic()
            measured = arms.feedback()
            if started >= next_target:
                elapsed, _, _ = bridge.step(measured, allow_simulated_clamp=True)
                next_target = started + .04  # the source trajectory has 25 Hz waypoints
            elif hands.fault():
                raise RuntimeError(f"Gripper fault: {hands.fault()}")
            arms.tick(measured)
            ticks += 1
            max_travel = max(max_travel, float(np.max(abs(np.array([arms.q[n] for n in JOINTS]) - plan.joints[0]))))
            max_grip_travel = max(max_grip_travel, float(np.max(abs(hands.measured_grip() - feedback_start))))
            if elapsed >= min(duration, plan.time[-1]):
                break
            time.sleep(max(0, started + arms.period - time.monotonic()))
    except BaseException:
        if bridge.active:
            bridge.stop(measured, fault=True)
        raise
    bridge.stop(arms.feedback())
    return dict(controller_ticks=ticks, replay_seconds=elapsed, max_commanded_arm_travel_rad=max_travel,
                max_measured_software_grip_travel_deg=max_grip_travel, stock_gripper_commands=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver-zip", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--seconds", type=float, default=2., help="Wall-clock software test; zero for audit only")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 0:
        parser.error("--seconds must be finite and nonnegative")
    args.out.mkdir(parents=True, exist_ok=False)
    plan = Plan.load(args.run)
    kin = robot_kinematics()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        api, safety = load_driver(args.driver_zip, directory)
        hands = api.open_grippers(directory, args.out / "driver-log", sim=True)
        try:
            result = audit(plan, kin, hands, safety, args.out)
            result.update(arm_feedback="ideal joint-position bench", gripper_backend="Raj software boards",
                          physical_devices_opened=False, mount="simulated, shear sign +1 both hands")
            result["command_sha256"] = plan.command_sha256
            result["status"] = "audit_only"
            if args.seconds:
                try:
                    result.update(exercise(plan, kin, hands, safety, args.seconds))
                except BaseException as error:
                    result.update(status="stopped", reason=str(error))
                    raise
                result["status"] = "completed"
        finally:
            hands.close()
            if "result" in locals():
                (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
