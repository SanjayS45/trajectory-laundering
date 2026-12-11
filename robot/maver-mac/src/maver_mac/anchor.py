"""Bottle-anchored replay targets: where the robot's finger pads must go so that the recorded bottle lands on a real one.

The plain replay (replay.arm_targets) copies each hand's motion relative to wherever the arm starts, and keeps the
arm's own gripper direction. To open a real bottle the pads have to be where the person's pads were, pointing the
same way, relative to the bottle. This module does that in four steps:

1. Recorded controller pose -> recorded pad pose, with the handheld rig's geometry (HANDHELD, derived 2026-12-09 in
   runs/umi_geometry_20261209). Gripper frame G: x = pointing direction (the camera's view), y = finger closing
   direction (image left), z = top. The axes are solid (camera gyro fit). The pad position on the rig is NOT well
   known: the person turned the wrist only ~2.5 deg rms while twisting the cap (the fingers' shear did the twist), so
   a pivot fit can't pin it.
2. Place each hand on its own contact: a shared yaw about the vertical, then for each hand a shift that puts its
   recorded pad centre, averaged over its contact window, on the real contact point: the right pads on the cap
   centre, the left pads on the bottle's axis at the holding height. A wrong rig pad offset then only bends the
   free-air approach (by about offset x turn angle), never the contacts. The scene is never tilted.
3. Pad pose -> deploy's TCP target, with the robot's own gripper mounting (RobotMount: G in deploy's TCP frame, and
   where the pad centre sits on the TCP's z axis).
4. `Reach` checks every target with deploy's arm model (the URDF and assembly the live session uses), joint limits
   included, before anything moves.

Nothing here talks to the robot.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import DEPLOY_ROOT
from .replay import SIDES

# ------------------------------------------------------------------ the handheld rig (UMI005 recordings)
# Rows: gripper axes x, y, z in controller axes (camera gyro fit: gains 1.01/0.96 left, 0.98/0.99 right).
_G_IN_CTRL = {
    "left": [[0.536, 0.623, -0.570], [-0.711, -0.030, -0.702], [-0.455, 0.781, 0.427]],
    "right": [[0.542, -0.636, -0.549], [0.716, 0.008, 0.698], [-0.439, -0.772, 0.460]],
}
# The pad centre in gripper axes: right from the cap-twist pivot fit (5 mm residual); left mirrored across the
# closing axis (the controller sits on the outer side of each gripper). check_left_pad() tests the mirror.
_PAD_IN_G = {"right": [0.104, -0.129, 0.051], "left": [0.104, 0.129, 0.051]}


def _orthonormal(rows):
    u, _, vt = np.linalg.svd(np.asarray(rows, float))
    r = u @ vt
    return r if np.linalg.det(r) > 0 else -r


HANDHELD = {s: dict(R_ctrl_G=_orthonormal(_G_IN_CTRL[s]).T,
                    pad_in_ctrl=_orthonormal(_G_IN_CTRL[s]).T @ np.asarray(_PAD_IN_G[s])) for s in SIDES}

CAP_TWIST_S = (7.0, 15.0)        # recording seconds: the right pads on the cap (session 2)


# ------------------------------------------------------------------ the robot's gripper mounting
@dataclass
class RobotMount:
    """G (pointing, closing, top) in deploy's TCP frame, and the pad centre on the TCP z axis.

    Default: pointing = TCP z (the grippers point down when TCP z does, seen 2026-12-08), top = TCP x, closing = -TCP y,
    as the robot's own gripper cameras suggest (fingers at the image bottom, the robot base behind). To be confirmed
    on the robot (to_do_list_2.md step 2). pad_z_m: the pad centre's distance from deploy's TCP along TCP z
    (deploy's TCP is 0.130 m out from the flange, for the old GP80): measured flange-to-pad distance minus 0.130."""
    R_tcp_G: np.ndarray = field(default_factory=lambda: np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]]))
    pad_z_m: float = 0.0
    # Extra pad-centre offset from deploy's TCP, in the gripper's own axes G (pointing, closing, top), metres: the
    # UMI gripper's pads need not sit on the TCP z axis. Measured on the robot (hand-eye check), not per bottle.
    pad_shift_g_m: tuple = (0., 0., 0.)

    def tcp_from_pad(self, R_pad, p_pad):
        """Pad pose(s) (R (..,3,3) G in base, p (..,3)) -> TCP pose(s) (R, p) in the robot base frame."""
        R_tcp = R_pad @ self.R_tcp_G.T
        pad_in_tcp = np.array([0., 0., self.pad_z_m]) + self.R_tcp_G @ np.asarray(self.pad_shift_g_m, float)
        return R_tcp, p_pad - R_tcp @ pad_in_tcp


# ------------------------------------------------------------------ recorded pads, the cap, the placement
def recorded_pads(traj, i0=0, i1=None):
    """side -> (R (N,3,3) gripper axes in the trajectory's robot-axes floor frame, p (N,3) pad centre)."""
    out = {}
    for s in SIDES:
        R_ctrl = Rotation.from_quat(traj.quat[s][i0:i1]).as_matrix()
        R = R_ctrl @ HANDHELD[s]["R_ctrl_G"]
        p = traj.pos[s][i0:i1] + R_ctrl @ HANDHELD[s]["pad_in_ctrl"]
        out[s] = (R, p)
    return out


def recorded_cap(traj, span=CAP_TWIST_S):
    """The cap centre in the trajectory frame: the right pad centre's median while it twists the cap, and the spread
    (m, 90th percentile distance from it: small when the pads really stayed on one point)."""
    k = (traj.t_rec >= span[0]) & (traj.t_rec <= span[1])
    _, p = recorded_pads(traj)["right"]
    c = np.median(p[k], axis=0)
    return c, float(np.percentile(np.linalg.norm(p[k] - c, axis=1), 90))


def check_left_pad(traj, span=CAP_TWIST_S):
    """The left pads hold the bottle below the cap, so their centre should be under the cap: horizontal distance (m,
    median) between the left pad centre and the cap axis, and how far below the cap it is (m)."""
    c, _ = recorded_cap(traj, span)
    k = (traj.t_rec >= span[0]) & (traj.t_rec <= span[1])
    _, p = recorded_pads(traj)["left"]
    d = p[k] - c
    return float(np.median(np.linalg.norm(d[:, :2], axis=1))), float(-np.median(d[:, 2]))


CONTACT_S = {"right": CAP_TWIST_S, "left": (4.0, 22.0)}     # session 2: right on the cap, left holding the bottle


@dataclass
class Placement:
    """Where the real bottle is. cap_m: the cap centre (robot base frame, x forward, y left, z up). hold_below_cap_m:
    how far below the cap centre the left pads hold the body (on the bottle's axis). yaw_deg: turn of the recorded
    scene about the vertical."""
    cap_m: tuple
    hold_below_cap_m: float = 0.10
    yaw_deg: float = 0.0

    def contact(self, side):
        c = np.asarray(self.cap_m, float)
        return c if side == "right" else c - [0., 0., self.hold_below_cap_m]

    def rotation(self):
        return Rotation.from_euler("z", self.yaw_deg, degrees=True).as_matrix()


def has_contacts(traj):
    """Coverage in the original recording clock, including for an offline slice."""
    return all(traj.t_rec[0] <= a and traj.t_rec[-1] >= b for a, b in CONTACT_S.values())


def anchored_targets(traj, placement, mount, i0=0, i1=None, contact_s=CONTACT_S):
    """(targets, pads). targets: side -> (positions (N,3), quaternions xyzw (N,4)) of deploy TCP targets for samples
    i0..i1. pads: side -> (R (N,3,3), p (N,3)) pad poses in the robot base frame (for the table guard)."""
    A = placement.rotation()
    full = recorded_pads(traj)
    targets, pads = {}, {}
    for s, (R, p) in recorded_pads(traj, i0, i1).items():
        a, b_ = contact_s[s]
        k = (traj.t_rec >= a) & (traj.t_rec <= b_)
        shift = placement.contact(s) - A @ np.median(full[s][1][k], axis=0)
        R_pad, p_pad = A @ R, p @ A.T + shift
        R_tcp, p_tcp = mount.tcp_from_pad(R_pad, p_pad)
        targets[s] = (p_tcp, Rotation.from_matrix(R_tcp).as_quat())
        pads[s] = (R_pad, p_pad)
    return targets, pads


# ------------------------------------------------------------------ reach: deploy's own arm model
URDF = DEPLOY_ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"  # what `robot api` sessions load
ASSEMBLY = DEPLOY_ROOT / "configs/hardware/lab_robot/assembly.yaml"
LIFT_M = 0.422                   # Historical offline baseline only. Hardware checks must seed from telemetry.
# Rest posture logged at the start of robot_api_20261209_065803 (IK starts here).
REST_Q = {"left": [1.5927, 1.5191, 1.5655, 0.0732, -0.0026, -0.3446, -0.0059],
          "right": [-1.5777, 1.5344, -1.5867, 0.0382, -1.3104, -0.4900, 0.1025]}


class Reach:
    """Damped least-squares IK on deploy's arm model, one arm at a time, joint limits enforced with a margin.
    A target counts as reachable when the solved pose is within tol_m / tol_deg of it."""

    def __init__(self, margin_rad=0.05, tol_m=0.005, tol_deg=3.0):
        import pinocchio as pin
        from hexfellow_deploy.robot.assembly import load_assembly
        from hexfellow_deploy.robot.kinematics import Kinematics
        self.pin = pin
        self.kin = Kinematics(URDF, load_assembly(ASSEMBLY))
        m = self.kin.model
        self.q0 = np.zeros(m.nq)
        lift = m.joints[m.getJointId("maver_x4_asm_URDF_joint_1")].idx_q
        self.q0[lift] = LIFT_M
        self.idx = self.kin.arm_indices
        for s in SIDES:
            self.q0[self.idx[s]] = REST_Q[s]
        self.lo = {s: m.lowerPositionLimit[self.idx[s]] + margin_rad for s in SIDES}
        self.hi = {s: m.upperPositionLimit[self.idx[s]] - margin_rad for s in SIDES}
        self.frame = self.kin.tcp_frames
        self.data = m.createData()
        self.tol_m, self.tol_rad = tol_m, np.radians(tol_deg)

    def seed(self, joints):
        """Start the IK from the arm's real posture: {joint name: rad} as MaverClient.state()["joints"] gives it.
        The same hand pose can be held with very different wrist postures (right arm, 2026-12-09: joint 5 at +0.18
        rad, the logged rest -1.31), and a path solved from the wrong one can look unreachable."""
        m = self.kin.model
        for name, value in (joints or {}).items():
            jid = m.getJointId(name)
            if jid < m.njoints:
                self.q0[m.joints[jid].idx_q] = value

    def seed_measured(self, joints, lift_m):
        """Install one complete snapshot atomically, never mixing two jobs or rest values."""
        from hexfellow_deploy.robot.joints import LEFT, RIGHT, LIFT
        def number(x):
            return type(x) in (float, int) and np.isfinite(x)
        if not isinstance(joints, dict) or not number(lift_m):
            raise ValueError("Missing joint state or lift measurement")
        if LIFT in joints and (not number(joints[LIFT]) or abs(joints[LIFT]-lift_m) > 1e-5):
            raise ValueError("Conflicting lift measurements")
        model = self.kin.model
        q = self.q0.copy()
        for name in [LIFT, *LEFT, *RIGHT]:
            value = lift_m if name == LIFT else joints.get(name)
            if not number(value):
                raise ValueError(f"Missing or nonfinite measurement for {name}")
            index = model.joints[model.getJointId(name)].idx_q
            if not model.lowerPositionLimit[index] <= value <= model.upperPositionLimit[index]:
                raise ValueError(f"Measured joint outside model limits: {name}")
            q[index] = value
        self.q0 = q

    def seed_live(self, state, *, vision_lift=None, previous=None):
        from .replay import RUNNING_PHASES
        if (state.get("phase") not in RUNNING_PHASES or state.get("fault") or state.get("stopping")
                or state.get("tcp_error")):
            raise ValueError("Robot session is not ready or reports a fault")
        age = state.get("age_s")
        if type(age) not in (float, int) or not 0 <= age <= .1:
            raise ValueError("Missing or stale joint state (over 100 ms)")
        self.seed_measured(state.get("joints"), state.get("lift_m"))
        if vision_lift is not None and not abs(vision_lift-state["lift_m"]) <= .005:
            raise ValueError("Lift changed since localization. Locate the bottle again.")
        if previous is not None:
            for side in SIDES:
                if np.max(abs(self.q0[self.idx[side]] - previous[self.idx[side]])) > .01:
                    raise ValueError("Arm moved since the reach check. Replan from the current state.")

    def fk(self, q, side):
        self.pin.framesForwardKinematics(self.kin.model, self.data, q)
        return self.data.oMf[self.frame[side]]

    def solve(self, side, p, R, q, iters=60, damping=1e-3):
        """(q, position error m, rotation error rad) for one target, starting at q (full model vector)."""
        pin, m = self.pin, self.kin.model
        goal = pin.SE3(np.asarray(R), np.asarray(p))
        idx = self.idx[side]
        q = q.copy()
        for _ in range(iters):
            cur = self.fk(q, side)
            err = pin.log6(cur.actInv(goal)).vector          # in the TCP's local frame
            if np.linalg.norm(err[:3]) < self.tol_m * .2 and np.linalg.norm(err[3:]) < self.tol_rad * .2:
                break
            J = pin.computeFrameJacobian(m, self.data, q, self.frame[side], pin.ReferenceFrame.LOCAL)[:, idx]
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err)
            q[idx] = np.clip(q[idx] + np.clip(dq, -.3, .3), self.lo[side], self.hi[side])
        cur = self.fk(q, side)
        e = pin.log6(cur.actInv(goal)).vector
        return q, float(np.linalg.norm(cur.translation - goal.translation)), float(np.linalg.norm(e[3:]))

    def check(self, targets, every=10):
        """targets: side -> (positions, quats). Checks every `every`-th sample (and the last). Returns per side:
        dict(checked, unreachable, worst_m, worst_deg, first_bad_index)."""
        out = {}
        for s in SIDES:
            pos, quat = targets[s]
            Rs = Rotation.from_quat(quat).as_matrix()
            ks = list(range(0, len(pos), every)) + ([len(pos) - 1] if (len(pos) - 1) % every else [])
            q = self.q0.copy()
            bad, worst_m, worst_r, first = 0, 0., 0., None
            for j, k in enumerate(ks):
                q, em, er = self.solve(s, pos[k], Rs[k], q, iters=200 if j == 0 else 60)
                worst_m, worst_r = max(worst_m, em), max(worst_r, er)
                if em > self.tol_m or er > self.tol_rad:
                    bad += 1
                    first = k if first is None else first
            out[s] = dict(checked=len(ks), unreachable=bad, worst_m=round(worst_m, 4),
                          worst_deg=round(float(np.degrees(worst_r)), 1), first_bad_index=first)
        return out


def table_clearance(pads, table_z, i_hold=None):
    """Lowest pad centre height above the table top (m), per side. A pad centre must stay well above the table:
    the fingers reach a few cm below it."""
    return {s: float(np.min(p[:, 2]) - table_z) for s, (_, p) in pads.items()}
