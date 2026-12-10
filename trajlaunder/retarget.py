"""Stage 3 -- embodiment retargeting: human hand trajectory -> robot joints.

Two ways to place a demonstration in the robot's workspace:

* **Task-frame re-anchoring** (preferred). A UMI demo records the pose of the
  object it was performed against. We re-express the hand trajectory relative
  to that object, then map it onto wherever the object is *now*. This is the
  right answer for a cap: the trajectory must hit the real bottle, not whatever
  spot happens to be most reachable.

* **Reachability search** (fallback). For corpus data with no object pose,
  search for the rigid placement that maximizes the fraction of IK-feasible
  waypoints.

Then every waypoint is solved by seeded IK and checked against five
feasibility conditions; where it fails, rotation about the tool's own approach
axis is relaxed before giving up, since a pusher does not care how it is rolled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from . import se3
from .episode import Episode
from .repair import retime_path
from .robot import Robot, home_q


@dataclass
class RetargetConfig:
    min_manipulability: float = 0.01   # Yoshikawa index floor
    max_condition: float = 120.0       # Jacobian condition-number ceiling
    max_dq_step: float = 0.25          # rad per sample: branch-continuity bound
    limit_margin: float = 0.03         # rad kept clear of every joint limit
    relax_angles: int = 16             # tool-Z angles tried when relaxing
    # Global tool-roll offsets tried for the whole trajectory, nominal first.
    roll_offsets: tuple = (0.0, np.pi, np.pi / 2, -np.pi / 2,
                           np.pi / 4, -np.pi / 4, 3 * np.pi / 4,
                           -3 * np.pi / 4)
    relax_pos_tol: float = 0.01        # m; larger position miss => unreachable
    max_consecutive_fail: int = 25     # abort a hopeless trajectory early
    joint_derate: float = 0.5          # fraction of datasheet qd/qdd limits
    min_feasible_frac: float = 1.0     # every waypoint must be executable


@dataclass
class RetargetResult:
    episode_id: str
    ok: bool
    q: np.ndarray                       # (N, 6) joint trajectory
    times: np.ndarray                   # (N,) timestamps after joint retiming
    targets: np.ndarray                 # (N, 4, 4) Cartesian targets used
    feasible: np.ndarray                # (N,) per-waypoint feasibility
    relaxed: np.ndarray                 # (N,) waypoints that needed relaxation
    metrics: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)


# ----------------------------------------------------------------------
# Placement
# ----------------------------------------------------------------------

def anchor_to_task(ep: Episode, T_task_now: np.ndarray) -> Episode:
    """Re-express a demo recorded against ``meta['T_task']`` onto ``T_task_now``.

    T_new = T_task_now @ inv(T_task_recorded) @ T_demo, applied to every pose.
    If the episode carries no task frame it is returned unchanged.
    """
    if "T_task" not in ep.meta:
        return ep
    T_rec = np.asarray(ep.meta["T_task"], dtype=float)
    M = T_task_now @ se3.inv_T(T_rec)
    out = ep.copy()
    out.poses = np.array([M @ T for T in ep.poses])
    out.meta["T_task"] = np.array(T_task_now, dtype=float)
    out.meta.setdefault("repairs", []).append(
        {"action": "anchor_to_task",
         "shift_m": float(np.linalg.norm(M[:3, 3]))})
    return out


def _placement_T(x: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """(dx, dy, dz, yaw) -> world transform rotating about a pivot."""
    dx, dy, dz, yaw = x
    R = se3.exp_so3(np.array([0.0, 0.0, yaw]))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pivot + np.array([dx, dy, dz]) - R @ pivot
    return T


def fit_placement(ep: Episode, robot: Robot, n_samples: int = 20,
                  seed: int = 0) -> np.ndarray:
    """Rigid placement maximizing IK feasibility, for demos with no task frame.

    Feasible-fraction is piecewise constant and useless to an optimizer, so we
    minimize a smooth surrogate -- the summed IK residual over a subsample of
    waypoints -- with Nelder-Mead from several starts, one of which is "leave
    it where it is". Yaw is about the demo's own centroid, so rotating the
    placement does not also fling it across the workspace.
    """
    idx = np.linspace(0, len(ep) - 1, n_samples).astype(int)
    poses = ep.poses[idx]
    pivot = poses[:, :3, 3].mean(axis=0)
    q_home = home_q()

    cfg = RetargetConfig()

    def cost(x):
        T = _placement_T(x, pivot)
        q = q_home.copy()
        total = 0.0
        for P in poses:
            q, ok, info = robot.ik(T @ P, q, max_iters=40)
            total += info["pos_err"] + 0.1 * info["rot_err"]
            # Score the placement on the same feasibility the retargeter will
            # enforce. Minimizing IK residual alone found placements where IK
            # converges with the forearm through the floor -- reachable on
            # paper, rejected by every later check. Found on the first real
            # GenRobot recording (no task frame, so this fallback ran).
            if ok and _check(robot, q, None, cfg):
                total += 0.05
        return total

    # Start from "move the centroid to a comfortable spot in front of the arm"
    # as well as from the identity, and keep the best.
    target = np.array([0.45, 0.0, 0.25])
    starts = [np.concatenate([target - pivot, [0.0]]),
              np.zeros(4),
              np.concatenate([target - pivot, [np.pi / 2]]),
              np.concatenate([target - pivot, [-np.pi / 2]])]
    best_x, best_c = None, np.inf
    for x0 in starts:
        res = minimize(cost, x0, method="Nelder-Mead",
                       options={"maxiter": 120, "xatol": 1e-3, "fatol": 1e-4})
        if res.fun < best_c:
            best_x, best_c = res.x, res.fun
    return _placement_T(best_x, pivot)


# ----------------------------------------------------------------------
# Per-waypoint IK with feasibility checks
# ----------------------------------------------------------------------

def _check(robot: Robot, q: np.ndarray, q_prev, cfg: RetargetConfig):
    """Return the list of feasibility conditions that ``q`` violates."""
    bad = []
    if not robot.within_limits(q, margin=cfg.limit_margin):
        bad.append("joint_limit")
    if robot.manipulability(q) < cfg.min_manipulability:
        bad.append("manipulability")
    if robot.condition_number(q) > cfg.max_condition:
        bad.append("singularity")
    if robot.self_collision(q):
        bad.append("self_collision")
    if robot.env_collision(q):
        bad.append("env_collision")
    if q_prev is not None and np.max(np.abs(q - q_prev)) > cfg.max_dq_step:
        bad.append("branch_jump")
    return bad


def _solve_waypoint(robot: Robot, T: np.ndarray, q_seed: np.ndarray,
                    q_prev, cfg: RetargetConfig):
    """Seeded IK, then bounded tool-Z relaxation if the nominal pose fails.

    Returns (q, ok, relaxed, violations, T_used).
    """
    q, conv, info = robot.ik(T, q_seed)
    bad = [] if conv else ["ik_no_solution"]
    bad += _check(robot, q, q_prev, cfg) if conv else []
    if not bad:
        return q, True, False, [], T

    # Relaxation only spends the tool-roll freedom, which changes orientation
    # and nothing else. If the solver could not get the tool *position* close,
    # the target is out of reach and no roll angle will fix it -- so do not
    # burn sixteen more IK solves proving it.
    if not conv and info["pos_err"] > cfg.relax_pos_tol:
        return q, False, False, ["out_of_reach"], T

    # Relaxation: spin the target about its own approach (tool-z) axis. For a
    # pusher the roll about the push direction is task-irrelevant, so this is a
    # free degree of freedom we are entitled to spend on feasibility. Prefer
    # the angle whose solution stays closest to the previous configuration.
    best = None
    z = T[:3, 2]
    for theta in np.linspace(-np.pi, np.pi, cfg.relax_angles, endpoint=False):
        if abs(theta) < 1e-9:
            continue
        Rz = se3.exp_so3(z * theta)
        T_r = T.copy()
        T_r[:3, :3] = Rz @ T[:3, :3]
        q_r, conv_r, _ = robot.ik(T_r, q_seed)
        if not conv_r:
            continue
        if _check(robot, q_r, q_prev, cfg):
            continue
        dist = 0.0 if q_prev is None else float(np.max(np.abs(q_r - q_prev)))
        if best is None or dist < best[0]:
            best = (dist, q_r, T_r)
    if best is not None:
        return best[1], True, True, [], best[2]
    return q, False, False, bad, T


def _candidate_branches(robot: Robot, T: np.ndarray, cfg: RetargetConfig,
                        n_random: int = 60, max_branches: int = 4,
                        seed: int = 0) -> list:
    """Distinct valid IK branches for the first waypoint, best-conditioned first.

    Every later waypoint inherits its branch from this one, so the choice is
    decisive -- and a handful of hand-picked seeds is not enough. The DLS
    solver started from the wrong place gets pinned against clamped joint
    limits and never converges, even when the pose has dozens of valid
    solutions (a frontal push pose had 34; all five fixed seeds missed them).
    So we combine the fixed seeds with deterministic random restarts, keep
    every converged solution that passes the full feasibility check, collapse
    near-duplicates, and rank by manipulability.
    """
    rng = np.random.default_rng(seed)
    fixed = [home_q(),
             np.array([0.0, -1.3, 1.6, -1.9, -1.57, 0.0]),
             np.array([0.0, -0.6, 2.4, 0.8, -1.0, -1.57]),
             np.array([0.3, -1.0, 1.4, -1.9, -1.57, 0.0]),
             np.array([-0.3, -1.0, 1.4, -1.9, -1.57, 0.0])]
    seeds = fixed + [rng.uniform(robot.q_min, robot.q_max)
                     for _ in range(n_random)]
    found = []
    for s0 in seeds:
        q, ok, _ = robot.ik(T, s0, max_iters=150)
        if not ok or _check(robot, q, None, cfg):
            continue
        if any(np.max(np.abs(q - f)) < 0.2 for f in found):
            continue
        found.append(q)
    # Rank: conventional elbow-up posture first, then best conditioned. Pure
    # manipulability ranking happily picked "reach over the back" branches
    # with the shoulder pan near -2.7 rad -- valid, but contorted, and far
    # closer to every obstacle than they needed to be.
    found.sort(key=lambda q: (not robot.elbow_up(q), -robot.manipulability(q)))
    return found[:max_branches] or [home_q()]


def _solve_trajectory(robot: Robot, poses: np.ndarray, q_start: np.ndarray,
                      cfg: RetargetConfig):
    """Seeded waypoint-by-waypoint solve from a given starting branch."""
    n = len(poses)
    q_traj = np.zeros((n, robot.n))
    feasible = np.zeros(n, dtype=bool)
    relaxed = np.zeros(n, dtype=bool)
    targets = poses.copy()
    violations = {}
    q_prev, q_seed = None, q_start
    consecutive_fail = 0
    for i in range(n):
        if consecutive_fail >= cfg.max_consecutive_fail:
            # Clearly unreachable on this branch: stop and leave the rest
            # marked infeasible. The feasible fraction becomes a lower bound,
            # which cannot change the verdict.
            q_traj[i:] = q_traj[i - 1]
            violations["aborted"] = int(n - i)
            break
        q, ok, rel, bad, T_used = _solve_waypoint(robot, poses[i], q_seed,
                                                  q_prev, cfg)
        q_traj[i], feasible[i], relaxed[i], targets[i] = q, ok, rel, T_used
        for b in bad:
            violations[b] = violations.get(b, 0) + 1
        # Carry the branch forward only from feasible solutions, so one bad
        # waypoint cannot drag the rest of the trajectory onto a new branch.
        if ok:
            q_prev = q_seed = q
            consecutive_fail = 0
        else:
            consecutive_fail += 1
    return q_traj, feasible, relaxed, targets, violations


# ----------------------------------------------------------------------
# Whole-trajectory retargeting
# ----------------------------------------------------------------------

def retarget(ep: Episode, robot: Robot | None = None,
             cfg: RetargetConfig | None = None,
             T_task_now: np.ndarray | None = None,
             allow_placement_search: bool = True) -> RetargetResult:
    """Map a Cartesian demo to a feasible, retimed joint trajectory."""
    robot = robot or Robot()
    cfg = cfg or RetargetConfig()

    work = ep
    anchor_shift = 0.0
    if T_task_now is not None and "T_task" in ep.meta:
        work = anchor_to_task(ep, T_task_now)
        anchor_shift = float(work.meta["repairs"][-1]["shift_m"])
    elif allow_placement_search and "T_task" not in ep.meta:
        T_place = fit_placement(ep, robot)
        work = ep.copy()
        work.poses = np.array([T_place @ T for T in ep.poses])

    n = len(work)
    # Search over a single tool-roll offset for the whole trajectory, then over
    # IK branches for its first waypoint. Roll about the push axis is
    # task-irrelevant for a pusher, so it is the first freedom we spend: on a
    # low frontal push the nominal roll hangs the wrist *below* the tool and
    # into the floor, while rolling 180 deg puts it safely above. Choosing the
    # roll once, globally, keeps the wrist from re-deciding (and flipping) at
    # every waypoint; per-waypoint relaxation remains as a local fallback.
    best = None
    branches_tried = 0
    chosen_roll = 0.0
    for roll in cfg.roll_offsets:
        Rz = se3.exp_so3(np.array([0.0, 0.0, roll]))
        poses = work.poses.copy()
        poses[:, :3, :3] = poses[:, :3, :3] @ Rz
        branches = _candidate_branches(robot, poses[0], cfg)
        done = False
        for q_start in branches:
            branches_tried += 1
            attempt = _solve_trajectory(robot, poses, q_start, cfg)
            frac = float(attempt[1].mean()) if n else 0.0
            if best is None or frac > best[0]:
                best = (frac, attempt)
                chosen_roll = roll
            if frac >= cfg.min_feasible_frac:
                done = True
                break
        if done:
            break
    q_traj, feasible, relaxed, targets, violations = best[1]
    violations = dict(violations)

    manip = np.array([robot.manipulability(q) for q in q_traj])
    cond = np.array([robot.condition_number(q) for q in q_traj])
    frac = float(feasible.mean()) if n else 0.0

    # Joint-space retiming. Cartesian limits were respected in Stage 2, but a
    # Cartesian-smooth path can still be a violent joint path near a
    # singularity, so re-check against the arm's own (derated) joint limits
    # and slow down only where needed.
    t_orig = work.times - work.times[0]
    t_joint = retime_path(q_traj, robot.qd_max * cfg.joint_derate,
                          robot.qdd_max * cfg.joint_derate)
    d_new = np.maximum(np.diff(t_orig), np.diff(t_joint))
    times = np.concatenate([[0.0], np.cumsum(np.maximum(d_new, 1e-4))])

    qd = np.gradient(q_traj, times, axis=0) if n > 2 else np.zeros_like(q_traj)
    reasons = []
    if frac < cfg.min_feasible_frac:
        reasons.append("unreachable")
    ok = not reasons

    metrics = {
        "feasible_frac": frac,
        "n_relaxed": int(relaxed.sum()),
        "min_manipulability": float(manip.min()) if n else 0.0,
        "max_condition": float(np.nanmax(cond[np.isfinite(cond)]))
        if np.any(np.isfinite(cond)) else np.inf,
        "max_dq_step": float(np.max(np.abs(np.diff(q_traj, axis=0))))
        if n > 1 else 0.0,
        "max_qd": float(np.max(np.abs(qd))) if n > 2 else 0.0,
        "duration": float(times[-1]) if n else 0.0,
        "violations": violations,
        "branches_tried": branches_tried,
        "tool_roll": float(chosen_roll),
        "anchor_shift_m": anchor_shift,
    }
    return RetargetResult(ep.episode_id, ok, q_traj, times, targets,
                          feasible, relaxed, metrics, reasons)
