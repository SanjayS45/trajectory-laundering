"""Bimanual bottle-cap unscrewing on the Hexfellow Maver X4, end to end.

The task, and why it has this shape
-----------------------------------
The LEFT arm holds the bottle body from the side; the RIGHT arm comes down
on the cap from above and ratchets it off. Ratcheting is forced by the arm:
the last wrist joint (``*_joint_7``) covers only +/-0.77 rad and joint 6
+/-0.84 rad, so one twist of the tool about the bottle axis is at most
~80-90 deg (with the other joints helping) and a full turn takes four or
more grip / twist / release / return strokes (``bottle.strokes_needed``).
This is the same manoeuvre as UMI005 session 2 (left holds 3-14 s, right
twists 7-15 s) and Maxwell's scripted MuJoCo cap removal (4 strokes, top-down
right tool, left tool horizontal at body height).

Unscrewing is counter-clockwise seen from above, i.e. a POSITIVE rotation
about world +z; the tool's ``twist`` angle (``bottle.cap_grasp_pose``)
increases during a stroke. The cap climbs ``THREAD_LEAD`` per turn, so the
held tool rises with it (helical stroke).

What the controller is allowed to know
--------------------------------------
The bottle pose comes from perception (the head camera), never from the
simulator. Joint feedback drives the abort on a stalled stroke (wrist
following error), the same signal available on hardware. Two simulator
readouts are used during execution and are named as oracles: the bottle
tilt (a safety abort that on hardware would be the head camera watching the
bottle) and ``cap_released`` (only to stop ratcheting early; without it the
planned stroke count, which covers ``turns_target`` turns, is executed).
Everything else ground-truth is confined to ``score()``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import se3
from .bottle import (BODY_D, BODY_GRASP_Z, CAP_CENTRE_Z, CAP_D, THREAD_LEAD,
                     TURNS_TO_RELEASE, Bottle, cap_grasp_pose, strokes_needed)

ARRIVE_POS = 0.007      # m   -- the deploy PoseExecutor's own arrival thresholds
ARRIVE_ROT = 0.06       # rad
JAW_OPEN = 0.04         # m per jaw joint (80 mm opening)
CONTACT_KEYS = ("bottle", "cap")    # scene body-name fragments of the task object


@dataclass
class TaskConfig:
    # One stroke: 80 deg is inside what the wrist can turn with margin while
    # the other joints keep the tool vertical (joint 7 alone spans 88 deg).
    stroke_deg: float = 80.0
    turns_target: float = TURNS_TO_RELEASE * 1.15   # planned turns (15% beyond release)
    max_strokes: int = 9                            # hard cap incl. extra strokes
    twist_speed: float = 0.9                        # rad/s mean wrist speed in a stroke
    return_speed: float = 1.4                       # rad/s, open-jaw return in air
    approach_speed: float = 0.03                    # m/s near the bottle
    joint_speed: float = 0.5                        # rad/s, free-space transits
    grip_settle_s: float = 0.6                      # jaw close/open time
    cap_hover: float = 0.04                         # m above the grasp before descending
    # Pad centre above the cap centre. The GP80 pads are 34 mm tall and the
    # cap 15 mm: centred on the cap, the pads reach into the body's shoulder,
    # and the closed jaws' CAD shells come within 0.1 mm of the neck ring
    # (found by the collision checker). 9 mm up: 0.9 mm from the neck, pad
    # lower edge still 0.5 mm below the cap skirt (whole cap height covered).
    cap_grasp_dz: float = 0.009
    cap_clear: float = 0.010                        # m rise after opening, before returning
    cap_lift: float = 0.03                          # m lift once released (cap is 15 mm tall; 50 mm runs the wrist into its limits)
    body_standoff: float = 0.05                     # m beyond the body surface (approach start)
    body_depth: float = 0.0                         # m past the bottle axis for the pad centre
    body_pitch_deg: tuple = (0.0, 10.0, 20.0)       # approach from level / slightly above
    approach_yaws_deg: tuple = tuple(range(90, 181, 10))
    twist_starts_deg: tuple = tuple(range(-180, 180, 15))
    min_margin: float = 0.05                        # rad to every joint limit at plan time
    clearance: float = 0.003                        # m collision margin at task poses
    # The neck is only 1 mm narrower than the cap, so jaws closed ON the cap
    # sit ~1 mm from it by construction: checked with this tighter margin.
    closed_clearance: float = 0.0003
    abort_tilt_deg: float = 12.0                    # oracle: bottle tipping in the hand
    abort_twist_lag: float = 0.35                   # rad of wrist following error = jammed
    use_release_oracle: bool = True                 # stop early once sim reports release


# ----------------------------------------------------------------------
# Geometry from the perceived bottle pose
# ----------------------------------------------------------------------

def bottle_from_pose(T_bottle: np.ndarray) -> Bottle:
    """The perceived base pose as a Bottle (assumed upright: yaw only)."""
    T = np.asarray(T_bottle, float)
    return Bottle(base_xy=(float(T[0, 3]), float(T[1, 3])), base_z=float(T[2, 3]),
                  yaw=float(np.arctan2(T[1, 0], T[0, 0])))


def body_pose(b: Bottle, approach_yaw: float, pitch: float = 0.0, roll_sign: int = 1,
              out: float = 0.0, depth: float = 0.0) -> np.ndarray:
    """Side grasp of the body. The hand comes FROM ``approach_yaw`` (about
    world z), tilted down by ``pitch``; tool z points at the bottle axis,
    jaws (tool y) close horizontally. The pad centre sits ``depth`` past the
    bottle axis, backed off ``out`` along the approach."""
    from . import hexreach as hr
    h = np.array([np.cos(approach_yaw), np.sin(approach_yaw), 0.0])   # axis -> hand
    toward = -np.cos(pitch) * h + np.array([0.0, 0.0, -np.sin(pitch)])
    perp = roll_sign * np.array([-h[1], h[0], 0.0])
    R = hr.frame(toward, perp)
    p = b.point(BODY_GRASP_Z) + toward * depth - toward * out
    return se3.make_T(R, p)


def cap_pose(b: Bottle, twist: float, rise: float = 0.0, up: float = 0.0,
             dz: float = 0.0) -> np.ndarray:
    return cap_grasp_pose(b, standoff=dz + up, twist=twist, rise=rise)


def rise_of(angle: float) -> float:
    return THREAD_LEAD * max(angle, 0.0) / (2 * np.pi)


# ----------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------

@dataclass
class Plan:
    T_bottle: np.ndarray
    bottle: Bottle
    approach: tuple = None            # (yaw, pitch, roll_sign)
    twist0: float = 0.0               # tool twist at the start of every stroke
    stroke: float = 0.0               # rad per stroke
    n_strokes: int = 0
    poses: dict = field(default_factory=dict)
    margins: dict = field(default_factory=dict)
    stroke_q: list = field(default_factory=list)    # planner IK along one stroke

    def stroke_poses(self, k: int, cfg: TaskConfig, n: int = 2):
        """Tool poses along stroke k (0-based), helical, n samples."""
        a0 = k * self.stroke
        return [cap_pose(self.bottle, self.twist0 + u * self.stroke,
                         rise=rise_of(a0 + u * self.stroke), dz=cfg.cap_grasp_dz)
                for u in np.linspace(0.0, 1.0, n)]


def _set_left_jaw(checker, opening: float):
    """Put the checker's LEFT jaw at an opening (hexreach only drives the right)."""
    if checker is None:
        return
    adr = getattr(checker, "_left_jaw_adr", None)
    if adr is None:
        try:
            adr = [int(checker.m.joint(n).qposadr[0])
                   for n in ("left_jaw_positive", "left_jaw_negative")]
        except KeyError:
            adr = []
        checker._left_jaw_adr = adr
    for a in adr:
        checker.d.qpos[a] = opening


def make_plan(world, cfg: TaskConfig, T_bottle: np.ndarray, checker=None,
              lift: float | None = None) -> Plan:
    """Every task pose from the PERCEIVED bottle pose, checked reachable
    (deploy model, joint-limit margin) and, with a checker, collision-free.

    Left: the body approach (yaw, pitch, roll) with the largest worst-case
    margin over standoff and grasp. Right: the stroke start twist whose whole
    stroke -- sampled along one continuous IK branch -- plus hover and the
    raised return keep the largest margin.
    """
    from . import hexreach as hr
    model = hr._model()[0]
    lift = world.lift_m if lift is None else lift
    b = bottle_from_pose(T_bottle)
    S = hr.seeds(6)
    stroke = np.radians(cfg.stroke_deg)
    n_strokes = min(strokes_needed(stroke, cfg.turns_target), cfg.max_strokes)
    plan = Plan(T_bottle=np.asarray(T_bottle, float).copy(), bottle=b, stroke=stroke,
                n_strokes=n_strokes)

    def ok_fn(side, margin, ignore=(), jaws=(None,)):
        if checker is None:
            return None

        def ok(q):
            return not any(checker.collisions(q, margin=margin, ignore=ignore,
                                              arms=(side,), jaw=j) for j in jaws)
        return ok

    # ---- left: body grasp ------------------------------------------------
    _set_left_jaw(checker, JAW_OPEN)
    best = (-9.0, None)
    for yaw in np.radians(cfg.approach_yaws_deg):
        for pitch in np.radians(cfg.body_pitch_deg):
            for rs in (1, -1):
                worst, q_prev = 9.0, None
                # standoff: nothing ignored; grasp: the bottle is held, ignore it
                for out, ign in ((BODY_D / 2 + cfg.body_standoff, ()),
                                 (0.0, CONTACT_KEYS)):
                    T = body_pose(b, yaw, pitch, rs, out=out, depth=cfg.body_depth)
                    seeds_ = ([q_prev] if q_prev is not None else []) + S
                    q, ok, _, _, lm = hr.best_solution(
                        T, "left", seeds_, lift, accept=ok_fn("left", cfg.clearance, ign),
                        margin=cfg.min_margin)
                    worst = min(worst, lm if ok else -1.0)
                    q_prev = q
                    if worst <= best[0]:
                        break
                if worst > best[0]:
                    best = (worst, (float(yaw), float(pitch), rs))
    plan.margins["left"], plan.approach = best
    if plan.approach is None or best[0] < cfg.min_margin:
        raise RuntimeError(f"no reachable, collision-free body grasp (best margin {best[0]:.3f})")
    yaw, pitch, rs = plan.approach
    P = plan.poses
    P["L_standoff"] = body_pose(b, yaw, pitch, rs, out=BODY_D / 2 + cfg.body_standoff,
                                depth=cfg.body_depth)
    P["L_grasp"] = body_pose(b, yaw, pitch, rs, depth=cfg.body_depth)

    # ---- right: cap stroke ---------------------------------------------
    idx = hr.arm_indices(model, "right")
    jaw_cap = CAP_D / 2
    acc_free = ok_fn("right", cfg.clearance, (), (JAW_OPEN,))
    acc_open = ok_fn("right", cfg.clearance, ("cap",), (JAW_OPEN,))
    acc_closed = ok_fn("right", cfg.closed_clearance, ("cap",), (jaw_cap,))
    acc_cap = None if checker is None else (lambda q: acc_open(q) and acc_closed(q))
    total = n_strokes * stroke
    best = (-9.0, None, None)
    for t0 in np.radians(cfg.twist_starts_deg):
        worst, qs = 9.0, []
        # hover, then the stroke at its HIGHEST rise (last stroke), then the
        # raised open-jaw return; the stroke is sampled along one branch.
        r_hi = rise_of(total - stroke)
        checks = [(cap_pose(b, t0, r_hi, cfg.cap_hover, cfg.cap_grasp_dz), acc_free)]
        checks += [(cap_pose(b, t0 + u * stroke, r_hi + rise_of(u * stroke), 0.0,
                             cfg.cap_grasp_dz), acc_cap) for u in np.linspace(0, 1, 7)]
        checks += [(cap_pose(b, t0 + u * stroke, r_hi + rise_of(stroke), cfg.cap_clear,
                             cfg.cap_grasp_dz), acc_cap) for u in (1.0, 0.5, 0.0)]
        checks += [(cap_pose(b, t0, 0.0, 0.0, cfg.cap_grasp_dz), acc_cap),
                   (cap_pose(b, t0 + stroke, rise_of(total) + cfg.cap_lift, 0.0,
                             cfg.cap_grasp_dz), acc_free)]
        q_prev = None
        for j, (T, acc) in enumerate(checks):
            if 2 <= j <= 7 and q_prev is not None:
                # continuity: the next stroke sample must come from the same branch
                q, ok, _, _, lm = hr.solve(T, "right", q_prev, lift, margin=cfg.min_margin)
                if ok and acc is not None and not acc(q):
                    ok = False
                if ok and np.max(np.abs(q[idx] - q_prev[idx])) > 0.5:
                    ok = False
            else:
                q, ok, _, _, lm = hr.best_solution(
                    T, "right", ([q_prev] if q_prev is not None else []) + S, lift,
                    accept=acc, margin=cfg.min_margin)
            worst = min(worst, lm if ok else -1.0)
            q_prev = q
            qs.append(q)
            if worst <= best[0]:
                break
        if worst > best[0]:
            best = (worst, float(t0), qs[1:8])
    plan.margins["right"], plan.twist0, plan.stroke_q = best
    if best[1] is None or best[0] < cfg.min_margin:
        raise RuntimeError(f"no reachable cap stroke of {cfg.stroke_deg:.0f} deg "
                           f"(best margin {best[0]:.3f})")
    t0 = plan.twist0
    P["R_hover"] = cap_pose(b, t0, 0.0, cfg.cap_hover, cfg.cap_grasp_dz)
    P["R_lift"] = cap_pose(b, t0 + stroke, rise_of(total) + cfg.cap_lift, 0.0, cfg.cap_grasp_dz)
    _set_left_jaw(checker, 0.0)
    return plan


# ----------------------------------------------------------------------
# Motion primitives (ported from the Jenga task)
# ----------------------------------------------------------------------

def pose_error(sim, side, T):
    M = sim.tcp(side)
    return (float(np.linalg.norm(M[:3, 3] - T[:3, 3])),
            se3.geodesic_angle(M[:3, :3], T[:3, :3]))


def check_arrival(sim, goals: dict, what: str = "", pos=ARRIVE_POS, rot=ARRIVE_ROT):
    """Fail loudly if an arm did not reach its goal (deploy PoseExecutor
    thresholds: < 7 mm, < 0.06 rad)."""
    for side, T in goals.items():
        pe, re = pose_error(sim, side, T)
        if pe > pos or re > rot:
            raise RuntimeError(f"{side} arm did not arrive{' at ' + what if what else ''}: "
                               f"{pe * 1e3:.1f} mm, {np.degrees(re):.1f} deg off")


def _move(sim, goals: dict, speed: float, min_s: float = 0.6, settle_s: float = 0.3,
          grip: dict | None = None, check: bool = True, what: str = ""):
    """Simultaneous min-jerk Cartesian moves, then settle."""
    starts = {s: sim.hold[s].copy() for s in goals}
    dist = max(np.linalg.norm(goals[s][:3, 3] - starts[s][:3, 3]) for s in goals)
    T = max(min_s, 1.875 * dist / max(speed, 1e-6))
    n = int(np.ceil(T / sim.dt))
    for k in range(1, n + 1):
        u = float(se3.min_jerk_scaling(k / n))
        sim.tick({s: se3.interp_T(starts[s], goals[s], u) for s in goals}, grip=grip)
    sim.idle(settle_s, grip=grip)
    if check:
        check_arrival(sim, goals, what)


def _joint_move(sim, goals: dict, joint_speed: float = 0.5, settle_s: float = 0.4,
                grip: dict | None = None, n_vias: int = 60, ignore=()):
    """Free-space move planned in joint space, validated twice, then run.

    A candidate route must be (1) collision-free against the scene with a
    1 cm margin (3 mm in its last quarter, which arrives next to the bottle
    by design) and (2) followed by the deploy IK in a kinematic dry run.
    Direct routes first, then "hand raised" Cartesian vias, then random via
    configurations. (Ported unchanged in logic from the Jenga task, where
    each requirement fixed a failure found in physics.)
    """
    from . import hexreach as hr
    model = hr._model()[0]
    checker = getattr(sim, "checker", None)
    arms = tuple(goals)

    def joint_path(qa, qb):
        span = float(np.max(np.abs(qb - qa)))
        n = int(np.ceil(max(0.8, 1.875 * span / joint_speed) / sim.dt))
        return [qa + float(se3.min_jerk_scaling(k / n)) * (qb - qa) for k in range(1, n + 1)]

    q0 = sim.q()
    per = {}
    for side, T in goals.items():
        c = hr.goal_candidates(T, side, q0, q0[0])
        if not c:
            raise RuntimeError(f"{side}: goal has no valid IK solution")
        per[side] = c

    def combos():
        for rank in range(max(len(c) for c in per.values())):
            q1 = q0.copy()
            for side, cands in per.items():
                ix = hr.arm_indices(model, side)
                q1[ix] = cands[min(rank, len(cands) - 1)][ix]
            yield q1

    reasons = []

    def try_route(q_goal, q_via=None):
        segs = [joint_path(q0, q_goal)] if q_via is None else \
            [joint_path(q0, q_via), joint_path(q_via, q_goal)]
        if checker is not None:
            for j, seg in enumerate(segs):
                pts = seg[::3] + [seg[-1]]
                cut = int(0.75 * len(pts)) if j == len(segs) - 1 else len(pts)
                ok, hit = checker.path_clear(pts[:cut], arms=arms, ignore=ignore)
                if ok and cut < len(pts):
                    ok, hit = checker.path_clear(pts[cut:], margin=0.003, arms=arms,
                                                 ignore=ignore)
                if not ok:
                    reasons.append(f"collision {hit[0].replace('maver_x4_asm_', '')}"
                                   f"<->{hit[1].replace('maver_x4_asm_', '')}")
                    return None
        qs = [q for seg in segs for q in seg]
        path = [{s: hr.pad_pose(q, s) for s in goals} for q in qs]
        worst, final, _ = hr.deploy_ik_dry_run(q0, path, sim.dt)
        if worst < 0.02 and final < 0.005:
            return qs
        reasons.append(f"deploy IK off by {final * 1e3:.0f} mm")
        return None

    qs, q_goal = None, None
    for q1 in combos():
        qs = try_route(q1)
        if qs is not None:
            q_goal = q1
            break
    if qs is None:
        start = {s: hr.pad_pose(q0, s) for s in goals}
        for q1 in combos():
            for frac in (1.0, 0.5, 0.0):
                for vz in (0.07, 0.14):
                    qv, ok_v = q0.copy(), True
                    for side, T in goals.items():
                        Tv = T.copy()
                        p = frac * T[:3, 3] + (1 - frac) * start[side][:3, 3]
                        Tv[:3, 3] = [p[0], p[1], max(T[2, 3], start[side][2, 3]) + vz]
                        c = hr.goal_candidates(Tv, side, q0, q0[0], max_candidates=2)
                        if not c:
                            ok_v = False
                            break
                        ix = hr.arm_indices(model, side)
                        qv[ix] = c[0][ix]
                    if not ok_v:
                        reasons.append("via unreachable")
                        continue
                    if checker is not None and checker.collisions(qv, margin=0.01, arms=arms):
                        reasons.append("via in collision")
                        continue
                    qs = try_route(q1, qv)
                    if qs is not None:
                        q_goal = q1
                        break
                if qs is not None:
                    break
            if qs is not None:
                break
    if qs is None:
        moving = np.concatenate([hr.arm_indices(model, s) for s in goals])
        lo, hi = model.lowerPositionLimit, model.upperPositionLimit
        rng = np.random.default_rng(0)
        q1s = list(combos())
        for i in range(n_vias):
            q1 = q1s[i % len(q1s)]
            qv = q0.copy()
            if i % 2 == 0:
                qv[moving] = 0.5 * (q0[moving] + q1[moving]) + rng.normal(0, 0.5, len(moving))
            else:
                qv[moving] = rng.uniform(lo[moving] * 0.8, hi[moving] * 0.8)
            qv[moving] = np.clip(qv[moving], lo[moving] + 0.05, hi[moving] - 0.05)
            if checker is not None and checker.collisions(qv, margin=0.01, arms=arms):
                reasons.append("random via in collision")
                continue
            qs = try_route(q1, qv)
            if qs is not None:
                q_goal = q1
                break
    if qs is None:
        raise RuntimeError(f"no collision-free transit the deploy IK will follow "
                           f"({len(reasons)} candidates): {Counter(reasons).most_common(6)}")
    for q in qs:
        sim.tick({s: hr.pad_pose(q, s) for s in goals}, grip=grip)
    for _ in range(int(0.5 / sim.dt)):
        sim.tick(goals, grip=grip)
    sim.idle(settle_s, grip=grip)
    check_arrival(sim, goals, "transit")
    return q_goal


# ----------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------

@dataclass
class RunResult:
    stage: str = "start"
    aborted: bool = False
    abort_reason: str = ""
    strokes_done: int = 0
    released_after_stroke: int | None = None
    commanded_turn_deg: float = 0.0
    max_tilt_deg: float = 0.0
    max_twist_lag_rad: float = 0.0
    strokes: list = field(default_factory=list)     # per-stroke records
    events: list = field(default_factory=list)


def _oracle(sim, name, default=None):
    fn = getattr(sim, name, None)
    if fn is None:
        return default
    try:
        return fn()
    except Exception:      # noqa: BLE001 -- a readout must never crash the controller
        return default


def _twist(sim, plan: Plan, cfg: TaskConfig, k: int, r: RunResult, grip_right: bool,
           reverse: bool = False, up: float = 0.0) -> str | None:
    """Rotate the right tool through stroke k (or back, jaws open), helical.

    Returns an abort reason or None. Watches the wrist's following error
    (robot feedback) and, if the simulator offers it, the bottle tilt."""
    b, t0, st = plan.bottle, plan.twist0, plan.stroke
    a_base = k * st
    speed = cfg.return_speed if reverse else cfg.twist_speed
    T_s = max(0.8, 1.875 * st / speed)
    n = int(np.ceil(T_s / sim.dt))
    for i in range(1, n + 1):
        u = float(se3.min_jerk_scaling(i / n))
        u = 1.0 - u if reverse else u
        if reverse:
            rise = rise_of(a_base + st)                       # raised return: stay at stroke-end rise
        else:
            rise = rise_of(a_base + u * st)
        T = cap_pose(b, t0 + u * st, rise, up, cfg.cap_grasp_dz)
        sim.tick({"right": T}, grip={"right": grip_right})
        _, lag = pose_error(sim, "right", T)
        r.max_twist_lag_rad = max(r.max_twist_lag_rad, lag)
        tilt = _oracle(sim, "bottle_tilt_deg")
        if tilt is not None:
            r.max_tilt_deg = max(r.max_tilt_deg, float(tilt))
            if tilt > cfg.abort_tilt_deg:
                return f"bottle tilted {tilt:.1f} deg during stroke {k + 1}"
        if not reverse and lag > cfg.abort_twist_lag:
            return f"stroke {k + 1} jammed: wrist {np.degrees(lag):.0f} deg behind"
    sim.idle(0.2, grip={"right": grip_right})
    return None


def execute(sim, plan: Plan, cfg: TaskConfig, log=print) -> RunResult:
    """Transit, hold the body, ratchet the cap, lift it. Robot feedback only
    (plus the two named oracles, see the module docstring)."""
    r = RunResult()
    P, b = plan.poses, plan.bottle
    sim.grip_cmd["left"] = True                 # True = open
    sim.grip_cmd["right"] = True
    OPEN, SHUT = True, False

    # 1. Left arm to its standoff, then in and close on the body.
    r.stage = "transit_left"
    _set_left_jaw(getattr(sim, "checker", None), JAW_OPEN)
    _joint_move(sim, {"left": P["L_standoff"]}, cfg.joint_speed,
                grip={"left": OPEN, "right": OPEN})
    r.stage = "grasp_body"
    _move(sim, {"left": P["L_grasp"]}, cfg.approach_speed, grip={"left": OPEN},
          check=False, what="body grasp")
    pe, re = pose_error(sim, "left", P["L_grasp"])
    if pe > 0.012 or re > 0.15:
        raise RuntimeError(f"left arm stopped short of the body grasp ({pe * 1e3:.0f} mm, "
                           f"{np.degrees(re):.0f} deg)")
    sim.idle(cfg.grip_settle_s, grip={"left": SHUT})
    r.events.append(("body_grasped", round(pe * 1e3, 1)))
    log(f"  left hand closed on the body ({pe * 1e3:.1f} mm from the planned grasp)")
    _set_left_jaw(getattr(sim, "checker", None), 0.0)
    if getattr(sim, "checker", None) is not None and hasattr(getattr(sim, "data", None), "qpos"):
        sim.checker.set_world(sim.data)        # bottle where the hand now holds it

    # 2. Right arm to the hover above the cap (left keeps holding).
    r.stage = "transit_right"
    _joint_move(sim, {"right": P["R_hover"]}, cfg.joint_speed,
                grip={"left": SHUT, "right": OPEN})
    log("  right hand above the cap")

    # 3. Ratchet: descend, grip, twist, release, rise, return.
    angle0 = _oracle(sim, "cap_turn_angle")
    for k in range(cfg.max_strokes):
        # rel: True / False from the release oracle, None without one
        rel = _oracle(sim, "cap_released") if cfg.use_release_oracle else None
        if rel:
            break
        if k >= plan.n_strokes and rel is not False:
            break           # planned strokes done; only a "still threaded" oracle asks for more
        r.stage = f"stroke_{k + 1}"
        a_base = k * plan.stroke
        T_grasp = cap_pose(b, plan.twist0, rise_of(a_base), 0.0, cfg.cap_grasp_dz)
        T_above = cap_pose(b, plan.twist0, rise_of(a_base), cfg.cap_clear, cfg.cap_grasp_dz)
        _move(sim, {"right": T_above}, cfg.approach_speed, grip={"right": OPEN},
              settle_s=0.1, what=f"above cap, stroke {k + 1}")
        _move(sim, {"right": T_grasp}, cfg.approach_speed / 2, grip={"right": OPEN},
              settle_s=0.1, check=False)
        grasp_err = pose_error(sim, "right", T_grasp)
        sim.idle(cfg.grip_settle_s, grip={"right": SHUT})
        a_before = _oracle(sim, "cap_turn_angle")
        why = _twist(sim, plan, cfg, k, r, SHUT)
        a_after = _oracle(sim, "cap_turn_angle")
        end_err = pose_error(sim, "right", sim.hold["right"])
        rec = dict(stroke=k + 1, commanded_deg=round(cfg.stroke_deg, 1),
                   grasp_err_mm=round(grasp_err[0] * 1e3, 2),
                   grasp_err_deg=round(float(np.degrees(grasp_err[1])), 2),
                   end_err_mm=round(end_err[0] * 1e3, 2),
                   end_err_deg=round(float(np.degrees(end_err[1])), 2))
        if a_before is not None and a_after is not None:
            rec["cap_turned_deg"] = round(float(np.degrees(a_after - a_before)), 1)
        r.strokes.append(rec)
        r.strokes_done = k + 1
        r.commanded_turn_deg += cfg.stroke_deg
        if why:
            r.aborted, r.abort_reason = True, why
            log("  ABORT " + why)
            sim.idle(cfg.grip_settle_s, grip={"right": OPEN})
            _move(sim, {"right": P["R_hover"]}, cfg.approach_speed, grip={"right": OPEN},
                  check=False)
            return r
        log(f"  stroke {k + 1}: commanded {cfg.stroke_deg:.0f} deg"
            + (f", cap turned {rec['cap_turned_deg']:.0f} deg" if "cap_turned_deg" in rec else ""))
        rel = _oracle(sim, "cap_released") if cfg.use_release_oracle else None
        if rel:
            r.released_after_stroke = k + 1
            log(f"  cap released after stroke {k + 1}")
            break
        if k + 1 >= plan.n_strokes and rel is not False:
            break           # last planned stroke: keep the cap gripped for the lift
        # release, rise, return the wrist in the air
        sim.idle(cfg.grip_settle_s, grip={"right": OPEN})
        T_end = cap_pose(b, plan.twist0 + plan.stroke, rise_of(a_base + plan.stroke),
                         cfg.cap_clear, cfg.cap_grasp_dz)
        _move(sim, {"right": T_end}, cfg.approach_speed, grip={"right": OPEN}, settle_s=0.1,
              check=False)
        _twist(sim, plan, cfg, k, r, OPEN, reverse=True, up=cfg.cap_clear)

    if angle0 is not None:
        a = _oracle(sim, "cap_turn_angle")
        r.events.append(("cap_turn_total_deg", round(float(np.degrees(a - angle0)), 1)))

    # 4. Lift the cap off with the jaws closed.
    r.stage = "lift"
    T_now = sim.hold["right"].copy()
    T_lift = T_now.copy()
    T_lift[2, 3] += cfg.cap_lift
    _move(sim, {"right": T_lift}, cfg.approach_speed, grip={"right": SHUT}, check=False)
    pe, _ = pose_error(sim, "right", T_lift)
    r.events.append(("lift_err_mm", round(pe * 1e3, 1)))
    r.stage = "done"
    log("  cap lifted")
    return r


# ----------------------------------------------------------------------
# Evaluation (ground truth -- never used by the controller)
# ----------------------------------------------------------------------

def score(sim, r: RunResult | None = None) -> dict:
    out = {}
    a = _oracle(sim, "cap_turn_angle")
    if a is not None:
        out["cap_turn_deg"] = round(float(np.degrees(a)), 1)
    for name in ("cap_released", "cap_rise", "bottle_tilt_deg"):
        v = _oracle(sim, name)
        if v is not None:
            out[name] = bool(v) if name == "cap_released" else round(float(v), 4)
    cp = _oracle(sim, "cap_pose")
    bp = _oracle(sim, "bottle_pose")
    if cp is not None:
        cp = np.asarray(cp)
        T = sim.tcp("right")
        out["cap_to_right_pad_mm"] = round(float(np.linalg.norm(cp[:3, 3] - T[:3, 3])) * 1e3, 1)
        if bp is not None:
            bp = np.asarray(bp)
            mouth = bp[:3, 3] + bp[:3, 2] * CAP_CENTRE_Z
            out["cap_above_seat_mm"] = round(float((cp[:3, 3] - mouth) @ bp[:3, 2]) * 1e3, 1)
    if "cap_to_right_pad_mm" in out:
        out["cap_in_hand"] = out["cap_to_right_pad_mm"] < 15.0
    out["success"] = bool(out.get("cap_released", False) and out.get("cap_in_hand", False)
                          and out.get("cap_above_seat_mm", 0.0) > 20.0)
    if r is not None:
        out.update(stage=r.stage, aborted=r.aborted, abort_reason=r.abort_reason,
                   strokes=r.strokes_done, released_after_stroke=r.released_after_stroke,
                   commanded_turn_deg=round(r.commanded_turn_deg, 1),
                   max_tilt_deg=round(r.max_tilt_deg, 2),
                   max_twist_lag_deg=round(float(np.degrees(r.max_twist_lag_rad)), 2),
                   per_stroke=r.strokes)
    return out


def run_task(sim, world, cfg: TaskConfig, T_bottle: np.ndarray, log=print):
    """Plan from the perceived bottle pose, then execute. Returns (RunResult, Plan)."""
    checker = getattr(sim, "checker", None)
    if checker is not None and hasattr(sim, "data") and hasattr(checker, "set_world"):
        try:
            checker.set_world(sim.data)        # bottle where it settled
        except Exception:                      # noqa: BLE001 -- KinematicSim's clock 'data'
            pass
    try:
        plan = make_plan(world, cfg, T_bottle, checker=checker)
    except RuntimeError as e:
        return RunResult(stage="plan", aborted=True, abort_reason=str(e)[:200]), None
    log(f"  plan: body approach yaw {np.degrees(plan.approach[0]):.0f} deg pitch "
        f"{np.degrees(plan.approach[1]):.0f} deg; stroke start {np.degrees(plan.twist0):.0f} deg, "
        f"{plan.n_strokes} x {cfg.stroke_deg:.0f} deg; margins "
        f"L {plan.margins['left']:.2f} R {plan.margins['right']:.2f} rad")
    try:
        r = execute(sim, plan, cfg, log=log)
    except RuntimeError as e:
        r = RunResult(stage="execute", aborted=True, abort_reason=str(e)[:300])
        log("  FAILED " + r.abort_reason)
    return r, plan


# ----------------------------------------------------------------------
# Perception in the loop
# ----------------------------------------------------------------------

def true_bottle_T(world) -> np.ndarray:
    """Ground-truth bottle base pose from the world parameters (evaluator /
    fallback only)."""
    xy = getattr(world, "bottle_xy", (0.40, -0.08))
    return Bottle(base_xy=tuple(xy), base_z=world.table_top_z,
                  yaw=float(getattr(world, "bottle_yaw", 0.0))).frame()


def perceive_bottle(sim, world, log=print):
    """Bottle pose from the head camera if ``perception.estimate_bottle_pose``
    exists (called like ``estimate_tower_pose``: rgb, K, T_cam, marker kwargs,
    table_z); otherwise the world's ground truth, flagged.

    Returns (T_bottle, source, info) with source "perception" or
    "ground_truth (<why>)".
    """
    try:
        from . import perception as pc
        fn = getattr(pc, "estimate_bottle_pose", None)
        if fn is None:
            raise AttributeError("perception.estimate_bottle_pose not available")
        T_cam = pc.camera_pose_in_base(sim.measured()["joint_positions"])
        kw = dict(marker_offset=world.marker_offset, marker_size=world.marker_size,
                  marker_id=world.marker_id, table_z=world.table_top_z)
        import inspect
        params = inspect.signature(fn).parameters
        if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
            kw = {k: v for k, v in kw.items() if k in params}
        out = fn(sim.render_head(), sim.plant.scene.camera_k, T_cam, **kw)
        T, info = out if isinstance(out, tuple) else (out, {})
        if T is None:
            raise RuntimeError(f"bottle not detected ({info})")
        T = np.asarray(T, float)
        err = float(np.linalg.norm(T[:2, 3] - true_bottle_T(world)[:2, 3]))
        info = dict(info or {}, xy_error_mm=round(err * 1e3, 2))
        log(f"  bottle perceived at {np.round(T[:3, 3], 4)} ({err * 1e3:.1f} mm from truth)")
        return T, "perception", info
    except Exception as e:      # noqa: BLE001 -- any perception failure -> flagged fallback
        log(f"  perception unavailable ({type(e).__name__}: {e}); USING GROUND TRUTH")
        return true_bottle_T(world), f"ground_truth ({type(e).__name__}: {str(e)[:120]})", {}


def align_deploy_paths(log=print) -> str | None:
    """Point hexsim's deploy paths at the checkout whose package is imported.

    hexsim picks the first populated checkout (robot/ before external/), but
    the running interpreter imports ``hexfellow_deploy`` from one specific
    checkout, and its scene builder refuses robot resources from another
    commit ("Robot source commit differs from scene's pinned source"). When
    the two differ, use the imported one. Returns a note when it changed
    anything (recorded in the run output), else None.
    """
    from . import hexsim
    from hexfellow_deploy.robot import upstream
    root = Path(upstream.PROJECT_ROOT).resolve()
    if Path(hexsim.HEX).resolve() == root:
        return None
    old = hexsim.HEX
    for name in ("CONTROLLER", "BASE_SCENE", "URDF", "ASSEMBLY", "CARRY_POSE"):
        v = getattr(hexsim, name, None)
        if v is not None:
            setattr(hexsim, name, root / Path(v).relative_to(old))
    hexsim.HEX = root
    note = f"hexsim deploy paths moved from {old} to the imported checkout {root}"
    log("  " + note)
    try:
        from . import hexreach
        hexreach._model.cache_clear()
    except Exception:          # noqa: BLE001
        pass
    return note
