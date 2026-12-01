"""Translate a mounted-UMI replay into Zi's paired TCP actions and Raj's jaw targets."""
import csv
import hashlib
import io
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
from hexfellow_deploy.interfaces.contract import Action, validate_sensor_packet
from hexfellow_deploy.robot.joints import LEFT, RIGHT, LIFT, SIDES

JOINTS = LEFT + RIGHT
JAW_COLUMNS = [f"{side}_umi_{finger}_servo_rad" for side in SIDES for finger in SIDES]


def jaw_targets(servo_rad):
    """Invert the Hunter CAD convention used by work/umi-demo/retarget.py."""
    fingers = np.rad2deg(np.asarray(servo_rad).reshape(-1, 2, 2))
    opening = 45.60 + (fingers[:, :, 0] - fingers[:, :, 1]) / 2
    shear = fingers.mean(axis=2)
    return np.stack((opening, shear), axis=2)


@dataclass
class Plan:
    time: np.ndarray
    recording_time: np.ndarray
    joints: np.ndarray
    grip: np.ndarray
    lift: float
    run: Path
    command_sha256: str

    @classmethod
    def load(cls, run):
        run = Path(run)
        fixture = run / "run-fixture.json"
        if not fixture.exists():
            fixture = run / "fixture.json"
        lift = float(json.loads(fixture.read_text())["sim_lift_m"])
        keys = ["replay_time_s", "recording_time_s", *[f"position_{j}_rad" for j in JOINTS], *JAW_COLUMNS]
        commands = (run / "sim-commands.csv").read_bytes()
        reader = csv.DictReader(io.StringIO(commands.decode("utf-8")))
        if sorted(reader.fieldnames or []) != sorted(keys):
            raise ValueError("Unexpected joint or gripper columns in sim-commands.csv")
        rows = np.array([[float(row[key]) for key in keys] for row in reader])
        if len(rows) < 2 or not np.isfinite(rows).all() or not np.isfinite(lift):
            raise ValueError("Replay needs at least two finite waypoints and a finite lift")
        if rows[0, 0] != 0 or np.any(np.diff(rows[:, :2], axis=0) <= 0):
            raise ValueError("Replay and recording clocks must increase, and replay must start at zero")
        return cls(rows[:, 0], rows[:, 1], rows[:, 2:16], jaw_targets(rows[:, 16:]), lift, run, hashlib.sha256(commands).hexdigest())

    def require_lab_run(self):
        registration = json.loads((self.run / "registration.json").read_text())
        report = json.loads((self.run / "feasibility.json").read_text())
        if registration.get("scene_placement") != "external_registration" or registration.get("source") != "external_camera_frame":
            raise ValueError("The replay requires a measured lab registration")
        if self.command_sha256 != report.get("command_sha256"):
            raise ValueError("Regenerate a motion report for this exact motor-command file")
        if report.get("frames") != len(self.time) or report.get("frames_passing_motion_screen") != len(self.time):
            raise ValueError("The complete trajectory must pass its replay motion screen")
        with (self.run / "frame-review.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != len(self.time) or any(r["within_motion_screen"] not in {"1", "True"} for r in rows):
            raise ValueError("Per-waypoint motion review is incomplete or contains flagged poses")
        for key, expected in (("replay_time_s", self.time), ("recording_time_s", self.recording_time)):
            if not np.allclose([float(r[key]) for r in rows], expected, rtol=0, atol=1e-5):
                raise ValueError("Motion review and motor-command timestamps differ")

    def action(self, kinematics, joints):
        # Zi commands his configured TCP. Evaluate that same TCP at the retargeted joint angles.
        kinematics.update({LIFT: self.lift, **dict(zip(JOINTS, joints))})
        targets = {}
        for side in SIDES:
            pose = kinematics.pose(side)
            targets[side] = dict(position_m=pose.translation.tolist(),
                                 quaternion_xyzw=Rotation.from_matrix(pose.rotation).as_quat().tolist(),
                                 gripper_open=0)  # required schema field; manual TCP control leaves GP80 inactive
        return Action.from_dict(targets).to_dict()

    def sample(self, seconds):
        if not 0 <= seconds <= self.time[-1]:
            raise ValueError("Requested sample outside replay")
        end = max(1, int(np.searchsorted(self.time, seconds)))
        start = end - 1
        weight = (seconds - self.time[start]) / (self.time[end] - self.time[start])
        return (self.joints[start] + weight * (self.joints[end] - self.joints[start]),
                self.grip[start] + weight * (self.grip[end] - self.grip[start]))


def driver_limits(targets, pair, safety):
    """Predict driver limits before dispatch, including its measured finger-contact floor."""
    flags = set()
    for side, hand, (opening, shear) in zip(SIDES, pair.hands(), targets):
        board_shear = pair.shear_sign(hand) * shear
        cmd = safety.clamp_grip(opening, board_shear, hand.facts, hand.cfg.position_source)
        effective = np.array([(cmd.L + cmd.R) / 2, (cmd.L - cmd.R) / 2])
        if not np.allclose(effective, [opening, board_shear], rtol=0, atol=1e-7):
            flags.add(f"{side}:range")
        if effective[0] < safety.closed_floor(effective[1], hand.facts):
            flags.add(f"{side}:contact_floor")
    return sorted(flags)


def rate_limited_intervals(plan, pair):
    """Mark intervals whose requested finger speed exceeds a board's track-mode planner."""
    flags = np.zeros(len(plan.time), dtype=bool)
    for i, hand in enumerate(pair.hands()):
        if hand.cfg.fast_moves != "off":
            raise ValueError("This replay is validated for the driver's default track mode")
        opening, shear = plan.grip[:, i].T
        shear = shear * pair.shear_sign(hand)
        finger_deg = np.column_stack([opening + shear, opening - shear])
        rates = np.abs(np.diff(finger_deg, axis=0)) / np.diff(plan.time)[:, None]
        flags[1:] |= np.any(rates > hand.planner.rate_dps() + 1e-7, axis=1)
    return flags


class ReplayBridge:
    """Called on the arm owner's control clock. The owner retains IK, publication and shutdown."""
    def __init__(self, plan, kinematics, manual_control, grippers, safety):
        self.plan = plan
        self.kinematics = kinematics
        self.arms = manual_control
        self.hands = grippers
        self.safety = safety
        self.sequence = 0
        self.active = False
        self.started = None
        self.prepared = False

    def prepare(self):
        self.prepared = False
        if not self.hands.sim_boards:
            self.plan.require_lab_run()
            for i, targets in enumerate(self.plan.grip):
                flags = driver_limits(targets, self.hands.pair, self.safety)
                if flags:
                    raise ValueError(f"Waypoint {i} exceeds limits for the mounted grippers: {flags}")
            if rate_limited_intervals(self.plan, self.hands.pair).any():
                raise ValueError("Retime the trajectory to the mounted driver’s finger-speed limits")
        self.prepared = True

    def begin(self, measured):
        validate_sensor_packet(measured)
        if self.active:
            raise RuntimeError("Replay already active")
        if self.hands.ready() or self.hands.fault():
            raise RuntimeError(f"Grippers unavailable: {self.hands.ready() or self.hands.fault()}")
        if measured["gripper_state"] != dict(left="absent", right="absent"):
            raise ValueError("Zi's controller must have both stock gripper channels inactive")
        if not self.hands.sim_boards:
            if not self.prepared:
                raise RuntimeError("Check the mounted driver and full lab trajectory before enabling")
            joints = measured["joint_positions"]
            if (abs(joints[LIFT] - self.plan.lift) > .01
                    or np.max(abs(np.array([joints[n] for n in JOINTS]) - self.plan.joints[0])) > .05):
                raise ValueError("Measured lift or arms differ from the replay start pose")
            grip_start = self.hands.measured_grip().reshape(2, 2)
            if not np.isfinite(grip_start).all() or np.max(abs(grip_start - self.plan.grip[0])) > 2.:
                raise ValueError("Measured jaws differ from the replay start by over 2 degrees")
        if not 0 <= time.monotonic() - measured["timestamp_s"] <= .1:
            raise ValueError("Fresh arm feedback required at start")
        self.sequence += 1
        self.session = self.sequence
        now = time.monotonic()
        self.active = True
        try:
            self.arms.receive(dict(id=self.session, operation="interactive_enable", created_s=now), measured, now)
        except BaseException:
            self.stop(measured, fault=True)
            raise
        self.started = time.monotonic()

    def step(self, measured, *, allow_simulated_clamp=False):
        if not self.active:
            raise RuntimeError("Begin the replay before sending targets")
        try:
            now = time.monotonic()
            elapsed = min(now - self.started, self.plan.time[-1])
            if not 0 <= now - measured["timestamp_s"] <= 0.1:
                raise RuntimeError("Arm feedback is stale")
            why = self.hands.fault()
            if why:
                raise RuntimeError(f"Gripper fault: {why}")
            obs = self.hands.observation()
            # A board sample can arrive just after this 25 Hz tick. Wait briefly without
            # renewing either device's target lease or accepting stale observations.
            while not obs["fresh"] and time.monotonic() < now + .012 and not self.hands.fault():
                time.sleep(.001)
                obs = self.hands.observation()
            if not obs["fresh"] or self.hands.fault():
                raise RuntimeError(f"Gripper feedback is stale: {obs['why']}")
            joints, grip = self.plan.sample(elapsed)
            flags = driver_limits(grip, self.hands.pair, self.safety)
            sim = bool(self.hands.sim_boards) and all(not g.real for g in self.hands.pair.hands())
            if flags and not (allow_simulated_clamp and sim):
                raise ValueError(f"Gripper target exceeds driver limits: {flags}")
            action = self.plan.action(self.kinematics, joints)
            self.sequence += 1
            self.arms.receive(dict(id=self.sequence, session=self.session, operation="interactive_target",
                                   action=action, created_s=now, expires_s=now + .1), measured, now)
            if time.monotonic() >= now + .1 or self.hands.fault():
                raise RuntimeError("Arm target expired or gripper faulted before paired dispatch")
            limited = self.hands.set_target(grip, now)
            if self.hands.fault() or (any(limited) and not (allow_simulated_clamp and sim)):
                raise RuntimeError(f"Gripper target refused or limited: {limited}, {self.hands.fault()}")
            return elapsed, obs, flags
        except BaseException:
            self.stop(measured, fault=True)
            raise

    def stop(self, measured, *, fault=False):
        self.active = False
        try:
            self.arms.stop(measured, "UMI replay fault" if fault else "UMI replay finished")
        except BaseException:
            if not self.hands.freeze("arm_hold_failed"):
                raise RuntimeError("Arm HOLD and gripper release were not confirmed")
            raise
        if fault:
            if not self.hands.freeze("arm_or_gripper_replay_fault"):
                raise RuntimeError("The gripper driver did not confirm both releases")
        else:
            self.hands.hold()
