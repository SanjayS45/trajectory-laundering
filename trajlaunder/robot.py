"""Serial-manipulator kinematics for a UR5-class 6R arm.

Design note that matters: the link chain below is the *single source of truth*.
Both the analytic kinematics in this module and the MuJoCo XML in
``trajlaunder.scene`` are generated from it. That is deliberate. The usual way
this project fails is that the IK solver and the simulator are built from two
separately-transcribed parameter sets that differ in the fourth decimal place,
and you spend three days of lab time chasing a discrepancy that was a typo.
Here a feasibility result in sim is a feasibility result for the solver by
construction.

Conventions: twists and Jacobians are ordered ``[omega; v]`` (angular first),
matching ``se3.log_se3`` and ``se3.adjoint``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import se3

PI_2 = np.pi / 2.0


def rpy_to_R(r: float, p: float, y: float) -> np.ndarray:
    """Fixed-axis XYZ (roll-pitch-yaw) to rotation matrix, URDF convention."""
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


@dataclass(frozen=True)
class Link:
    """One revolute joint: fixed offset from the parent, then rotation."""
    name: str
    xyz: tuple
    rpy: tuple
    axis: tuple


# Collision radius of each link, used both by the retargeter's environment
# check and by the MuJoCo scene, so the two agree on how fat the arm is.
LINK_RADII = (0.055, 0.050, 0.042, 0.036, 0.036, 0.034)
FLANGE_XYZ = (0.0, 0.0823, 0.0)

# Standard UR5 kinematic parameters (ROS industrial URDF).
UR5_LINKS = (
    Link("shoulder_pan",  (0.0, 0.0, 0.089159),    (0.0, 0.0, 0.0),  (0, 0, 1)),
    Link("shoulder_lift", (0.0, 0.13585, 0.0),     (0.0, PI_2, 0.0), (0, 1, 0)),
    Link("elbow",         (0.0, -0.1197, 0.425),   (0.0, 0.0, 0.0),  (0, 1, 0)),
    Link("wrist_1",       (0.0, 0.0, 0.39225),     (0.0, PI_2, 0.0), (0, 1, 0)),
    Link("wrist_2",       (0.0, 0.093, 0.0),       (0.0, 0.0, 0.0),  (0, 0, 1)),
    Link("wrist_3",       (0.0, 0.0, 0.09465),     (0.0, 0.0, 0.0),  (0, 1, 0)),
)

# Fixed flange -> tool-centre-point transform.
#
# The ROS-industrial ``ee_link`` frame points its *x*-axis out of the flange,
# which is a trap: every approach-axis convention downstream (and the UMI
# gripper's own frame) uses *z* as the approach direction. We therefore use a
# ``tool0``-style frame -- z out of the flange, obtained by rolling -90 deg
# about x -- and extend it by a 12 cm pusher finger. The length is deliberate:
# it keeps the wrist housing clear of the bottle while the fingers work the cap.
PUSHER_LEN = 0.12
# 4.5 mm radius leaves 3 mm of clearance to the layers above and below a
# 15 mm block. At 6 mm the margin was 1.5 mm, less than the servo's tracking
# error, and the pusher scraped neighbouring layers on nearly every push.
PUSHER_RADIUS = 0.0045
TOOL_XYZ = (0.0, 0.0823 + PUSHER_LEN, 0.0)
TOOL_RPY = (-PI_2, 0.0, 0.0)


@dataclass
class Robot:
    """A 6R serial arm with limits and the kinematics the pipeline needs."""

    links: tuple = UR5_LINKS
    tool_xyz: tuple = TOOL_XYZ
    tool_rpy: tuple = TOOL_RPY

    # Joint position limits (rad). Tighter than the UR5's +-2pi on purpose:
    # unrestricted wrists make IK branch-hopping far more likely, and we would
    # rather reject a waypoint than execute a 350-degree wrist flip.
    q_min: np.ndarray = field(default_factory=lambda: np.array(
        [-np.pi, -np.pi, -2.7, -np.pi, -np.pi, -np.pi]))
    q_max: np.ndarray = field(default_factory=lambda: np.array(
        [np.pi, 0.0, 2.7, np.pi, np.pi, np.pi]))

    # UR5e datasheet limits.
    qd_max: np.ndarray = field(default_factory=lambda: np.array(
        [2.09, 2.09, 3.14, 3.14, 3.14, 3.14]))
    qdd_max: np.ndarray = field(default_factory=lambda: np.full(6, 5.0))

    # The environment the arm must keep clear of: a floor plane and a list of
    # axis-aligned boxes ``(lo, hi)``. Without these the solver will happily
    # return branches that fold the forearm through the floor or swing the
    # elbow through the bottle -- which it did, until this was added.
    floor_z: float = 0.0
    obstacles: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.links)

    # ------------------------------------------------------------------
    # Forward kinematics
    # ------------------------------------------------------------------

    def _offsets(self):
        """Constant parent->joint transforms, built once and cached.

        They depend only on the chain geometry, never on q, yet FK and the
        Jacobian were rebuilding them on every call -- the profile showed it
        as the single largest cost in retargeting.
        """
        cache = getattr(self, "_offsets_cache", None)
        if cache is None:
            cache = [se3.make_T(rpy_to_R(*l.rpy), np.array(l.xyz))
                     for l in self.links]
            axes = [np.array(l.axis, dtype=float) for l in self.links]
            tool = se3.make_T(rpy_to_R(*self.tool_rpy), np.array(self.tool_xyz))
            cache = (cache, axes, tool)
            object.__setattr__(self, "_offsets_cache", cache)
        return cache

    def _tool_T(self) -> np.ndarray:
        return self._offsets()[2]

    def fk_all(self, q: np.ndarray):
        """Return the world transform of every joint frame, plus the TCP.

        The intermediate frames are what the geometric Jacobian and the
        collision proxy are built from, so we compute them once.
        """
        offs, axes, tool = self._offsets()
        T = np.eye(4)
        frames = []
        for i in range(len(offs)):
            T = T @ offs[i]
            frames.append(T.copy())          # joint frame, before rotation
            R_j = se3.exp_so3(axes[i] * q[i])
            T[:3, :3] = T[:3, :3] @ R_j
        T_tcp = T @ tool
        return frames, T_tcp

    def fk(self, q: np.ndarray) -> np.ndarray:
        """TCP pose."""
        return self.fk_all(q)[1]

    # ------------------------------------------------------------------
    # Differential kinematics
    # ------------------------------------------------------------------

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Geometric Jacobian in the world frame, ordered ``[omega; v]``.

        Column i is the twist produced by unit velocity of joint i:
        angular part is the joint axis in world coordinates, linear part is
        ``z_i x (p_tcp - p_i)``.
        """
        return self.fk_jacobian(q)[1]

    def fk_jacobian(self, q: np.ndarray):
        """TCP pose and geometric Jacobian from a single pass along the chain.

        IK needs both on every iteration; computing them together halves the
        cost versus calling :meth:`fk` and :meth:`jacobian` separately.
        """
        frames, T_tcp = self.fk_all(q)
        offs, axes, _ = self._offsets()
        p_e = T_tcp[:3, 3]
        J = np.zeros((6, self.n))
        for i in range(self.n):
            Ti = frames[i]
            z_i = Ti[:3, :3] @ axes[i]
            J[:3, i] = z_i
            J[3:, i] = np.cross(z_i, p_e - Ti[:3, 3])
        return T_tcp, J

    def manipulability(self, q: np.ndarray) -> float:
        """Yoshikawa index sqrt(det(J J^T)). Zero exactly at a singularity."""
        J = self.jacobian(q)
        d = np.linalg.det(J @ J.T)
        return float(np.sqrt(max(d, 0.0)))

    def condition_number(self, q: np.ndarray) -> float:
        """Jacobian condition number; blows up near singularities.

        Complements manipulability: the determinant can look healthy while one
        direction is still nearly lost, and it is that direction that produces
        the joint-velocity spike on hardware.
        """
        s = np.linalg.svd(self.jacobian(q), compute_uv=False)
        if s[-1] < 1e-12:
            return np.inf
        return float(s[0] / s[-1])

    # ------------------------------------------------------------------
    # Inverse kinematics
    # ------------------------------------------------------------------

    @staticmethod
    def pose_error(T_cur: np.ndarray, T_des: np.ndarray) -> np.ndarray:
        """World-frame error twist ``[omega; v]`` from current to desired."""
        R_c, p_c = se3.split_T(T_cur)
        R_d, p_d = se3.split_T(T_des)
        w = R_c @ se3.log_so3(R_c.T @ R_d)
        v = p_d - p_c
        return np.concatenate([w, v])

    def ik(self, T_des: np.ndarray, q0: np.ndarray,
           pos_tol: float = 1e-4, rot_tol: float = 1e-3,
           max_iters: int = 120, damping: float = 0.05,
           weights: np.ndarray | None = None):
        """Damped-least-squares IK, seeded at ``q0``.

        Seeding is not an optimization detail here -- it is how we get
        joint-space branch continuity along a trajectory. Solving each waypoint
        independently lets the solver return elbow-up at step k and elbow-down
        at k+1, and the arm will try to slam between them.

        ``weights`` scales the six error components, letting callers say "I care
        less about rotation about the tool axis" -- which is what powers the
        bounded relaxation in :mod:`trajlaunder.retarget`.

        Returns ``(q, ok, info)``.
        """
        q = np.array(q0, dtype=float).copy()
        W = np.ones(6) if weights is None else np.asarray(weights, dtype=float)

        for it in range(max_iters):
            T_cur, J = self.fk_jacobian(q)
            err = self.pose_error(T_cur, T_des)
            e_rot = float(np.linalg.norm(err[:3]))
            e_pos = float(np.linalg.norm(err[3:]))
            if e_pos < pos_tol and e_rot < rot_tol:
                return q, True, {"iters": it, "pos_err": e_pos,
                                 "rot_err": e_rot}

            Jw = J * W[:, None]
            ew = err * W
            # Damped least squares: stable through singularities, where the
            # pseudo-inverse would command unbounded joint velocity.
            lam2 = damping ** 2
            dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + lam2 * np.eye(6), ew)

            step = float(np.linalg.norm(dq))
            if step > 0.3:                   # trust region
                dq *= 0.3 / step
            q = np.clip(q + dq, self.q_min, self.q_max)

        T_cur = self.fk(q)
        err = self.pose_error(T_cur, T_des)
        return q, False, {"iters": max_iters,
                          "pos_err": float(np.linalg.norm(err[3:])),
                          "rot_err": float(np.linalg.norm(err[:3]))}

    # ------------------------------------------------------------------
    # Feasibility helpers
    # ------------------------------------------------------------------

    def within_limits(self, q: np.ndarray, margin: float = 0.0) -> bool:
        return bool(np.all(q >= self.q_min + margin)
                    and np.all(q <= self.q_max - margin))

    def self_collision(self, q: np.ndarray, min_dist: float = 0.08) -> bool:
        """Cheap self-collision proxy: wrist-to-base-column proximity.

        Not a substitute for the simulator's broad-phase check -- MuJoCo does
        the authoritative test in :mod:`trajlaunder.simulate`. This exists so
        the IK loop can reject obviously-folded configurations without paying
        for a physics step on every waypoint.
        """
        frames, T_tcp = self.fk_all(q)
        p_tcp = T_tcp[:3, 3]
        # Distance from the TCP to the vertical axis through the base.
        radial = float(np.hypot(p_tcp[0], p_tcp[1]))
        if radial < min_dist and p_tcp[2] < 0.3:
            return True
        # Tool dropping below the mounting plane.
        if p_tcp[2] < 0.01:
            return True
        return False

    def collision_points(self, q: np.ndarray):
        """Sample points along each link, each with that link's radius.

        Endpoints and midpoint of every joint-to-joint segment, plus the wrist
        segment out to the flange. The pusher finger is deliberately excluded:
        its tip is *supposed* to touch the object.
        """
        frames, _ = self.fk_all(q)
        origins = [f[:3, 3] for f in frames]
        # Flange position in the last body frame (after the last joint).
        offs, axes, _ = self._offsets()
        T_last = frames[-1].copy()
        T_last[:3, :3] = T_last[:3, :3] @ se3.exp_so3(axes[-1] * q[-1])
        flange = T_last[:3, :3] @ np.array(FLANGE_XYZ) + T_last[:3, 3]
        ends = origins[1:] + [flange]
        pts = []
        for i, (a, b) in enumerate(zip(origins, ends)):
            r = LINK_RADII[i]
            for u in (0.0, 0.5, 1.0):
                pts.append(((1 - u) * a + u * b, r))
        return pts

    def env_collision(self, q: np.ndarray, margin: float = 0.01) -> bool:
        """True if any link comes within ``margin`` of the floor or an obstacle."""
        for p, r in self.collision_points(q):
            if p[2] - r < self.floor_z + margin:
                return True
            for lo, hi in self.obstacles:
                lo = np.asarray(lo) - (r + margin)
                hi = np.asarray(hi) + (r + margin)
                if np.all(p > lo) and np.all(p < hi):
                    return True
        return False

    def elbow_up(self, q: np.ndarray) -> bool:
        """Elbow joint above the shoulder joint -- the conventional posture."""
        frames, _ = self.fk_all(q)
        return bool(frames[2][2, 3] > frames[1][2, 3])

    def reach(self) -> float:
        """Approximate maximum reach, used to seed the workspace search."""
        total = 0.0
        for link in self.links:
            total += float(np.linalg.norm(link.xyz))
        total += float(np.linalg.norm(self.tool_xyz))
        return total


def home_q() -> np.ndarray:
    """A sane, well-conditioned starting configuration away from singularity."""
    return np.array([0.0, -1.0, 1.2, -1.3, -1.57, 0.0])
