"""Build common-frame wrist targets and solve joint-limited IK for both UMI tools."""

from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from model import SIDES, STEMS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bottle-quality"))
from retarget_inputs import read_timeline


def load_targets(path, fixture, base_tag, hz, *, timeline=None):
    t, hands = read_timeline(path) if timeline is None else timeline
    ref = fixture["reference_time_s"]
    pos_ref = fixture.get("position_reference_time_s", ref)
    if not (t[0] <= ref <= t[-1] and t[0] <= pos_ref <= t[-1]):
        raise ValueError("Reference time lies outside the recording")
    times = np.linspace(t[0], t[-1], int(np.ceil((t[-1] - t[0]) * hz)) + 1)
    tag_rot = Rotation.from_matrix(base_tag[:3, :3])
    common_rot = tag_rot * Rotation.from_euler(
        "z", fixture["floor_to_tag_yaw_deg"], degrees=True
    )
    anchor = base_tag[:3, 3] + tag_rot.apply(
        np.array(fixture["bottle_center_in_tag_m"])
        + [0, 0, fixture["bottle_grasp_height_m"]]
    )
    target_xyz, target_rot, jaws, missing = [], [], [], {}
    for side in SIDES:
        hand = hands[side]
        xyz, quat = hand.xyz, hand.quat
        tracker = Rotation.from_quat(quat)
        ori = Slerp(t, tracker)
        tip = xyz + tracker.apply(fixture["tracker_to_grasp_local_m"][side])
        if side == "left":
            floor_anchor = np.array([np.interp(pos_ref, t, v) for v in tip.T])
        tip = np.column_stack([np.interp(times, t, v) for v in tip.T])
        target = anchor + common_rot.apply(tip - floor_anchor)
        if side == "right" and "right_grasp_alignment" in fixture:
            correction = np.asarray(
                fixture["right_grasp_alignment"]["time_and_tag_xyz_m"], dtype=float
            )
            if (
                correction.ndim != 2
                or correction.shape[1] != 4
                or len(correction) < 2
                or not np.isfinite(correction).all()
                or np.any(np.diff(correction[:, 0]) <= 0)
                or np.any(correction[[0, -1], 1:] != 0)
            ):
                raise ValueError(
                    "Right grasp alignment requires increasing times, finite XYZ and zero end offsets"
                )
            offset = np.column_stack(
                [
                    np.interp(times, correction[:, 0], axis)
                    for axis in correction[:, 1:].T
                ]
            )
            target += tag_rot.apply(offset)
        target_xyz.append(target)
        yaw, pitch = np.deg2rad(
            [fixture["approach_yaw_deg"][side], fixture["approach_pitch_deg"][side]]
        )
        z = np.array(
            [np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)]
        )
        x = fixture["jaw_axis_sign"][side] * np.array([-np.sin(yaw), np.cos(yaw), 0])
        approach = Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z]))
        roll = fixture.get("approach_roll_deg", {}).get(side, 0.0)
        if not np.isfinite(roll):
            raise ValueError("Grasp reference roll must be finite")
        if roll:
            approach = approach * Rotation.from_euler("z", roll, degrees=True)
        orientation_ref = fixture.get("orientation_reference_time_s", {}).get(side, ref)
        target_rot.append(
            (common_rot * ori(times) * ori(orientation_ref).inv() * approach).as_quat()
        )
        enc, good = hand.encoders, hand.has_encoders
        missing[side] = int((~good).sum())
        enc = (
            np.column_stack([np.interp(times, t[good], v[good]) for v in enc.T])
            - fixture["encoder_zero_deg"][side]
        )
        opening = enc @ fixture["encoder_to_opening"]
        if side == "right":
            opening_offset = fixture.get("right_opening_offset_deg", 0.0)
            if not np.isfinite(opening_offset):
                raise ValueError("Right opening offset must be finite")
            opening += opening_offset
        shear = enc @ fixture["encoder_to_shear"]
        jaws.append(
            np.deg2rad(
                np.column_stack([shear - (45.60 - opening), shear + (45.60 - opening)])
            )
        )
    return (
        times,
        np.stack(target_xyz, axis=1),
        np.stack(target_rot, axis=1),
        np.column_stack(jaws),
        missing,
    )


class Arm:
    def __init__(self, m, side, stem):
        joints = [m.joint(f"{stem}_joint_{n}").id for n in range(1, 8)]
        self.q = m.jnt_qposadr[joints]
        self.v = m.jnt_dofadr[joints]
        self.limits = m.jnt_range[joints]
        self.site = m.site(side + "_umi_tcp_fixed").id
        self.moving_site = m.site(side + "_umi_tcp").id
        self.act = [m.actuator("position_" + m.joint(j).name).id for j in joints]
        self.jaws = [
            m.actuator(side + "_umi_" + joint + "_servo").id for joint in SIDES
        ]
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros((3, m.nv))

    def solve(self, m, d, xyz, ori, steps):
        goal = Rotation.from_quat(ori)
        for k in range(steps + 1):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            dp = xyz - d.site_xpos[self.site]
            dr = (
                goal * Rotation.from_matrix(d.site_xmat[self.site].reshape(3, 3)).inv()
            ).as_rotvec()
            if (
                np.linalg.norm(dp) < 0.0008 and np.linalg.norm(dr) < 0.006
            ) or k == steps:
                break
            mujoco.mj_jacSite(m, d, self.jp, self.jr, self.site)
            J = np.vstack([self.jp[:, self.v], 0.16 * self.jr[:, self.v]])
            rhs = np.r_[dp, 0.16 * dr]
            # Drop joints whose unconstrained step pushes past an active limit.
            active = np.ones(7, dtype=bool)
            q = d.qpos[self.q]
            for _ in range(7):
                A = J[:, active]
                delta = np.zeros(7)
                delta[active] = A.T @ np.linalg.solve(
                    A @ A.T + 0.012**2 * np.eye(6), rhs
                )
                outward = ((q <= self.limits[:, 0] + 1e-7) & (delta < 0)) | (
                    (q >= self.limits[:, 1] - 1e-7) & (delta > 0)
                )
                if not outward.any():
                    break
                active[outward] = False
            q = np.clip(q + delta / max(1, np.max(abs(delta)) / 0.16), *self.limits.T)
            if np.max(abs(q - d.qpos[self.q])) < 1e-7:
                break
            d.qpos[self.q] = q
        return d.qpos[self.q].copy(), np.linalg.norm(dp), np.linalg.norm(dr)


def solve_plan(m, times, xyz, rot):
    arms = [Arm(m, s, stem) for s, stem in zip(SIDES, STEMS)]
    d = mujoco.MjData(m)
    seeds = [
        [1.41, 1.03, 0.16, 1.42, -2.64, 0.54, -0.72],
        [-0.88, 0.88, 0.17, 1.25, -0.68, -0.43, 0.12],
    ]
    commands = np.empty((len(times), 14))
    errors = np.empty((len(times), 2, 2))
    for j, arm in enumerate(arms):
        # Multiple elbow/wrist seeds for the initial pose, then continue from the previous frame.
        rng = np.random.default_rng(106)
        candidates = [seeds[j], np.zeros(7)] + list(rng.uniform(*arm.limits.T, (22, 7)))
        best = None
        for seed in candidates:
            d.qpos[arm.q] = seed
            q, pe, re = arm.solve(m, d, xyz[0, j], rot[0, j], 65)
            score = pe + 0.16 * re
            if best is None or score < best[0]:
                best = (score, q)
            if pe < 0.0008 and re < 0.006:
                break
        d.qpos[arm.q] = best[1]
        for i in range(len(times)):
            q, pe, re = arm.solve(m, d, xyz[i, j], rot[i, j], 14)
            commands[i, 7 * j : 7 * j + 7] = q
            errors[i, j] = [pe, re]
    return arms, commands, errors


def pose_and_range_checks(model, arms, commands, jaws, errors):
    """Per-waypoint IK tolerance and actuator range under the mounted-gripper model."""
    ids = [act for arm in arms for act in arm.act] + [act for arm in arms for act in arm.jaws]
    lower, upper = model.actuator_ctrlrange[ids].T
    controls = np.column_stack([commands, jaws])
    within_range = (np.isfinite(controls) & (controls >= lower - 1e-8) & (controls <= upper + 1e-8)).all(axis=1)
    ik_good = (errors[:, :, 0].max(axis=1) <= .01) & (errors[:, :, 1].max(axis=1) <= np.deg2rad(8))
    return ik_good, within_range
