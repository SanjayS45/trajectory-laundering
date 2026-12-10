"""Fast offline reachability for the Hexfellow, on its own Pinocchio model.

Running the full simulator to find out whether a pose is reachable costs
10-30 s per pose. This answers the same question in milliseconds using the
exact model the deploy IK uses (``UMIPinkIK(...).core.model``), so the
physical layout -- table height, tower position, lift height -- can be chosen
by search rather than by guessing. The layout is something the team will
reproduce in the lab, so it is worth optimizing.

The answer is conservative by design: a pose counts as reachable only with
margin to every joint limit (the deploy planning margin plus extra), because
a pose at the edge of the workspace is one the real robot's IK may refuse
or approach with large tracking error.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import se3


@lru_cache(maxsize=1)
def _model():
    from hexfellow_deploy.control.umi_ik import UMIPinkIK
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics
    from .hexsim import ASSEMBLY, CONTROLLER, URDF
    kin = Kinematics(URDF, load_assembly(ASSEMBLY))
    ik = UMIPinkIK(kin, CONTROLLER)
    model = ik.core.model
    T_pu = {s: np.array(ik.policy_T_umi[s].homogeneous) for s in ("left", "right")}
    return model, T_pu


def arm_indices(model, side):
    """Configuration indices of one arm's 7 joints (lift is index 0)."""
    names = [model.names[i] for i in range(1, model.njoints)]
    tag = "SLDASM_joint" if side == "left" else "SLDASM2_joint"
    return [k for k, n in enumerate(names) if tag in n]


def pad_pose(q, side):
    """Pad-centre TCP pose for configuration q."""
    import pinocchio as pin
    model, T_pu = _model()
    data = model.createData()
    pin.framesForwardKinematics(model, data, q)
    T = np.array(data.oMf[model.getFrameId(side + "_tcp")].homogeneous)
    return T @ np.linalg.inv(T_pu[side])


def solve(T_pad: np.ndarray, side: str, q_seed: np.ndarray, lift: float,
          margin: float = 0.06, iters: int = 200, free_roll: bool = False,
          free_axis: int = 2):
    """Damped least squares to a pad-centre pose with one arm.

    ``free_roll`` ignores rotation about one tool axis (``free_axis``: 0 = x,
    2 = z): true for a square-section poker about its own axis, where the
    roll is task-irrelevant.
    Returns (q, ok, pos_err_m, rot_err_rad, min_limit_margin_rad).
    """
    import pinocchio as pin
    model, T_pu = _model()
    data = model.createData()
    idx = arm_indices(model, side)
    fid = model.getFrameId(side + "_tcp")
    lo = model.lowerPositionLimit.copy()
    hi = model.upperPositionLimit.copy()
    q = q_seed.copy()
    q[0] = lift
    T_goal = T_pad @ T_pu[side]
    for _ in range(iters):
        pin.framesForwardKinematics(model, data, q)
        T = np.array(data.oMf[fid].homogeneous)
        ep = T_goal[:3, 3] - T[:3, 3]
        er = T[:3, :3] @ se3.log_so3(T[:3, :3].T @ T_goal[:3, :3])
        if free_roll:
            a = T_goal[:3, :3][:, free_axis]
            er = er - (er @ a) * a
        e = np.concatenate([ep, er])
        if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
            break
        J = pin.computeFrameJacobian(model, data, q, fid, pin.LOCAL_WORLD_ALIGNED)[:, idx]
        if free_roll:
            a = T_goal[:3, :3][:, free_axis]
            P = np.eye(3) - np.outer(a, a)
            J = np.vstack([J[:3], P @ J[3:]])
        Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
        dq = Jp @ e
        # Spend the 7th degree of freedom in the null space, pulling joints
        # toward mid-range. Without this, plain damped least squares rides
        # joints into their limits (joints 2, 6 and 7 pinned at the stop on
        # every pose tried), and a pose that is perfectly reachable with
        # margin gets reported as unreachable.
        mid = 0.5 * (lo[idx] + hi[idx])
        span = hi[idx] - lo[idx]
        grad = (mid - q[idx]) / (span ** 2) * 4.0
        dq = dq + (np.eye(len(idx)) - Jp @ J) @ (0.5 * grad)
        n = np.linalg.norm(dq)
        if n > 0.2:
            dq *= 0.2 / n
        q[idx] = np.clip(q[idx] + dq, lo[idx] + 1e-3, hi[idx] - 1e-3)
    pin.framesForwardKinematics(model, data, q)
    T = np.array(data.oMf[fid].homogeneous)
    pe = float(np.linalg.norm(T_goal[:3, 3] - T[:3, 3]))
    Rerr = T[:3, :3].T @ T_goal[:3, :3]
    if free_roll:
        a_now, a_goal = T[:3, :3][:, free_axis], T_goal[:3, :3][:, free_axis]
        re = float(np.arccos(np.clip(a_now @ a_goal, -1, 1)))
    else:
        re = se3.geodesic_angle(T[:3, :3], T_goal[:3, :3])
    lm = float(np.min(np.minimum(q[idx] - lo[idx], hi[idx] - q[idx])))
    ok = pe < 1e-3 and re < 0.01 and lm >= margin
    return q, ok, pe, re, lm


def best_solution(T_pad, side, seeds, lift, accept=None, **kw):
    """Try several seeds; keep the solution with the largest limit margin.

    ``accept(q) -> bool`` (e.g. a collision check) must also hold for a
    solution to count as ok; different seeds land on different IK branches,
    and often only some of them clear the tower.
    """
    best = None
    for qs in seeds:
        q, ok, pe, re, lm = solve(T_pad, side, qs, lift, **kw)
        if ok and accept is not None and not accept(q):
            ok = False
        key = (ok, lm if ok else -pe - re)
        if best is None or key > best[0]:
            best = (key, q, ok, pe, re, lm)
    return best[1:]


def seeds(n: int = 12, seed: int = 0):
    """Deterministic random seeds plus the deploy scene's hanging pose."""
    model, _ = _model()
    rng = np.random.default_rng(seed)
    lo, hi = model.lowerPositionLimit, model.upperPositionLimit
    out = [np.clip(np.zeros(model.nq), lo, hi)]
    for _ in range(n):
        out.append(rng.uniform(lo * 0.8, hi * 0.8))
    return out


def frame(z, y_hint):
    """Rotation with tool z along ``z`` and tool y as close to ``y_hint``."""
    z = np.asarray(z, float)
    z /= np.linalg.norm(z)
    y = np.asarray(y_hint, float)
    y = y - (y @ z) * z
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


# ----------------------------------------------------------------------
# Validation against the deploy IK itself
# ----------------------------------------------------------------------

def deploy_ik_dry_run(q_start: np.ndarray, targets: list, dt: float):
    """Run the actual deploy IK (UMIPinkIK) kinematically along a target list.

    The deploy IK receives only Cartesian targets and resolves the arm's
    redundancy its own way (posture regularization toward a human-like null
    pose), so it may not follow a path that this module's own solver finds
    feasible. This is the check that matters, because it is the IK the real
    robot runs. The plant is kinematic (reference = measured), so this tests
    redundancy resolution and limits, not tracking lag.

    ``targets`` is a list of {side: 4x4 pad pose} per control tick.
    Returns (max_error_m, final_error_m, q_final).
    """
    from hexfellow_deploy.control.umi_ik import UMIPinkIK
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.robot.joints import JOINTS
    from hexfellow_deploy.robot.kinematics import Kinematics
    from .hexsim import ASSEMBLY, CONTROLLER, URDF

    def packet(q, v, t):
        return dict(timestamp_s=float(t), joint_positions=dict(zip(JOINTS, map(float, q))),
                    joint_velocities=dict(zip(JOINTS, map(float, v))),
                    gripper_state=dict(left="closed", right="closed"))

    ik = UMIPinkIK(Kinematics(URDF, load_assembly(ASSEMBLY)), CONTROLLER)
    q = np.asarray(q_start, float).copy()
    v = np.zeros_like(q)
    hold = {s: pad_pose(q, s) for s in ("left", "right")}
    ik.initialize_reference(packet(q, v, 0.0), stationary_reference=True)
    worst, err = 0.0, 0.0
    for k, tg in enumerate(targets, start=1):
        hold.update(tg)
        ik.track({s: (T[:3, 3], T[:3, :3]) for s, T in hold.items()})
        try:
            qref, _ = ik.step(packet(q, v, k * dt))
        except RuntimeError:
            return np.inf, np.inf, q
        q_new = np.array([qref[n] for n in JOINTS])
        v = (q_new - q) / dt
        q = q_new
        err = max(float(np.linalg.norm(pad_pose(q, s)[:3, 3] - T[:3, 3]))
                  for s, T in tg.items())
        worst = max(worst, err)
    return worst, err, q


def goal_candidates(T_pad, side, q_start, lift, free_roll=False, n_seeds=16,
                    margin=0.03, max_candidates=5, free_axis=2):
    """Distinct valid IK solutions for a goal, least joint travel first."""
    model, _ = _model()
    idx = arm_indices(model, side)
    out = []
    for qs in [q_start] + seeds(n_seeds):
        q, ok, pe, re, lm = solve(T_pad, side, qs, lift, margin=margin, free_roll=free_roll,
                                  free_axis=free_axis)
        if not ok:
            continue
        if any(np.max(np.abs(q[idx] - o[idx])) < 0.15 for o in out):
            continue
        out.append(q)
    out.sort(key=lambda q: float(np.sum(np.abs(q[idx] - q_start[idx]))))
    return out[:max_candidates]


class KinematicSim:
    """The HexSim interface with physics replaced by the deploy IK alone.

    ``jenga_task.execute`` runs on this unchanged, so a full task can be
    rehearsed -- every transit, Cartesian move and arrival check, through the
    real deploy IK -- in seconds instead of minutes. It answers "will the
    controller carry out this plan?" and nothing about contact: the plant is
    kinematic (measured = reference), so there is no tracking lag and no
    tower. Use it to choose layouts and reject plans; use HexSim to test them.
    """

    class _Clock:
        time = 0.0

    def __init__(self, world, lift=None):
        import yaml
        from hexfellow_deploy.control.umi_ik import UMIPinkIK
        from hexfellow_deploy.robot.assembly import load_assembly
        from hexfellow_deploy.robot.joints import JOINTS
        from hexfellow_deploy.robot.kinematics import Kinematics
        from .hexsim import ASSEMBLY, BASE_SCENE, CONTROLLER, URDF
        self.world = world
        self.JOINTS = JOINTS
        from .hexsim import start_joints
        init = start_joints(world)
        self._q = np.array([float(init[n]) for n in JOINTS])
        self._q[0] = world.lift_m if lift is None else lift
        self._v = np.zeros_like(self._q)
        self.ik = UMIPinkIK(Kinematics(URDF, load_assembly(ASSEMBLY)), CONTROLLER)
        self.dt = self.ik.dt
        self.data = self._Clock()
        self.ik.initialize_reference(self._packet(), stationary_reference=True)
        self.hold = {s: pad_pose(self._q, s) for s in ("left", "right")}
        self.grip_cmd = {"left": None, "right": None}
        self.fine_contact = False
        # Rehearsals check collisions too, against the same scene geometry.
        self.checker = checker_for_world(world)

    def _packet(self):
        return dict(timestamp_s=float(self.data.time),
                    joint_positions=dict(zip(self.JOINTS, map(float, self._q))),
                    joint_velocities=dict(zip(self.JOINTS, map(float, self._v))),
                    gripper_state=dict(left="closed", right="closed"))

    def q(self):
        return self._q.copy()

    def tcp(self, side):
        return pad_pose(self._q, side)

    _pad_pose_world = tcp

    def poker_tip(self):
        T = self.tcp("left")
        return T[:3, 3] + T[:3, 0] * self.world.poker_reach      # poker along tool x

    def tick(self, targets=None, grip=None, twists=None):
        if targets:
            self.hold.update({s: np.asarray(T, float) for s, T in targets.items()})
        if grip:
            self.grip_cmd.update(grip)
        self.ik.track({s: (T[:3, 3], T[:3, :3]) for s, T in self.hold.items()})
        qref, _ = self.ik.step(self._packet())
        q_new = np.array([qref[n] for n in self.JOINTS])
        self._v = (q_new - self._q) / self.dt
        self._q = q_new
        self.data.time += self.dt

    def idle(self, seconds, grip=None):
        for _ in range(int(round(seconds / self.dt))):
            self.tick(grip=grip)


# ----------------------------------------------------------------------
# Collision checking on the scene's own MuJoCo model
# ----------------------------------------------------------------------

class CollisionChecker:
    """Kinematic collision check of arm configurations against the world.

    The deploy IK has no environment collision avoidance, so on hardware a
    path must be collision-free *before* it is sent. Planned joint paths are
    checked here against the table, the tower and the robot's own body, using
    the scene's own MuJoCo geometry with a clearance margin. This exists
    because physics found what the IK-only rehearsal could not: a transit that
    swung the left gripper into the robot's base and the right forearm into
    the table.
    """

    def __init__(self, model, data_ref, margin: float = 0.01):
        import copy
        import mujoco
        from hexfellow_deploy.robot.joints import JOINTS
        self.mj = mujoco
        self.m = copy.copy(model)
        self.m.geom_margin[:] = margin          # report anything within `margin`
        self._margin = margin
        self.default_margin = margin
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = data_ref.qpos           # blocks where they actually are
        self.d.mocap_pos[:] = data_ref.mocap_pos
        self.d.mocap_quat[:] = data_ref.mocap_quat
        self.qadr = [int(self.m.joint(n).qposadr[0]) for n in JOINTS]
        self.right_jaw_adr = [int(self.m.joint(n).qposadr[0])
                              for n in ("right_jaw_positive", "right_jaw_negative")]
        names = [self.m.body(int(self.m.geom_bodyid[g])).name for g in range(self.m.ngeom)]

        def group(n):
            if "SLDASM2_link" in n or n in ("maver_x4_asm_mount2", "robot2_base") \
                    or n.startswith("right_jaw"):
                return "right_arm"
            if "SLDASM_link" in n or n in ("maver_x4_asm_mount1", "robot_base") \
                    or n.startswith("left_jaw"):
                return "left_arm"
            if n.startswith("entity_") or n in ("world", ""):
                return "env"
            return "body"                       # base, wheels, torso, lift, head
        self.group = np.array([group(n) for n in names])
        self.is_poker = np.array(["poker" in n for n in names])
        self.names = names
        # Pairs already within margin at the start pose are benign by
        # definition (the robot starts there): e.g. a shoulder mount sitting
        # next to the first link. Without this, the wheels resting on the
        # floor and similar contacts made every configuration "collide".
        self.baseline = set()
        self.baseline = set(self.collisions(np.array(
            [data_ref.qpos[a] for a in self.qadr])))

    def set_world(self, data_ref):
        self.d.qpos[:] = data_ref.qpos

    def collisions(self, q: np.ndarray, margin: float | None = None, ignore=(),
                   arms=("left", "right"), jaw: float | None = None):
        """Pairs (body_a, body_b) in contact or within margin at config q.

        ``margin`` overrides the clearance for this call (transits use 1 cm;
        working next to the tower needs a few mm). Bodies whose name contains
        any string in ``ignore`` (e.g. the block being grasped) are skipped.
        Only contacts of the arms in ``arms`` count: an arm parked next to
        the tower must not veto the other arm's route.
        """
        want = {a + "_arm" for a in arms}
        if margin is None:
            margin = getattr(self, "default_margin", self._margin)
        if margin != self._margin:
            self.m.geom_margin[:] = margin
            self._margin = margin
        self.d.qpos[self.qadr] = q
        if jaw is not None:                    # right jaw opening, 0 (closed) .. 0.04 (open)
            self.d.qpos[self.right_jaw_adr] = jaw
        self.mj.mj_fwdPosition(self.m, self.d)
        out = []
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if self.is_poker[g1] or self.is_poker[g2]:
                continue
            a, b = self.group[g1], self.group[g2]
            # Only an ARM touching something outside that same arm counts.
            if not (a in want or b in want) or a == b:
                continue
            pair = tuple(sorted((self.names[g1], self.names[g2])))
            if ignore and any(k in n for k in ignore for n in pair):
                continue
            if pair not in self.baseline:
                out.append(pair)
        return out

    def path_clear(self, qs, margin: float | None = None, ignore=(),
                   arms=("left", "right")) -> tuple:
        margin = self.default_margin if margin is None else margin
        for q in qs:
            hit = self.collisions(q, margin=margin, ignore=ignore, arms=arms)
            if hit:
                return False, hit[0]
        return True, None


def checker_for_world(world):
    """A CollisionChecker for a world, without keeping a simulator around."""
    from .hexsim import HexSim
    with HexSim(world=world) as sim:
        sim.idle(0.3)
        return CollisionChecker(sim.model, sim.data)
