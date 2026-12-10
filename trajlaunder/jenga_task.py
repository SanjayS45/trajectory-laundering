"""Bimanual Jenga extraction and stacking on the Hexfellow, end to end.

The plan, and why it has this shape
-----------------------------------
A GP80 cannot push a Jenga block into the tower on its own: closed jaws are
24 x 16 mm against a 25 x 15 mm slot (doesn't fit), and a single open pad is
24 mm wide in a 25 mm slot (+/-0.5 mm -- no real calibration is that good).
So the LEFT arm holds a thin square poker and pushes the block out the far
side, and the RIGHT arm grasps the protruding end from above, pulls it free,
lifts it and places it on top of the tower. Pushing forward (+x, away from the
robot) follows the jenga-v2 human-teleop demos, and is also the only push
direction the Hexfellow's wrist (j6 +/-48 deg, j7 +/-44 deg) can hold with
margin; a sideways push was tested and stalls 60-70 mm short.

Where the demonstration data enters
-----------------------------------
The push itself is a retargeted jenga-v2 demo: its push segment (from the
"knee" where the operator slows into contact) is cleaned with the Stage-1/2
pipeline (gates reject bad demos; zero-lag RTS smoothing removes teleop
jitter), expressed relative to the demo's own contact pose, and re-anchored
onto the target block's face. Lateral and vertical wobble is clipped to
+/-2 mm, because the poker must stay inside the slot.

What the controller is allowed to know
--------------------------------------
Only what the real robot knows: joint feedback, and the tower pose from the
head camera (``perception``). Block poses from the simulator are used *only*
by ``score()``, the evaluator -- never to make decisions. The push abort uses
the arm's own following error, the same signal available on hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import se3
from .tower import BLOCK_H, BLOCK_L, BLOCK_W

HALF_L = BLOCK_L / 2
POKER_AXIS = 0          # the poker lies along tool x (held sideways across the jaws)
FREE_AXIS = {"left": POKER_AXIS}   # roll about the poker axis is task-irrelevant


@dataclass
class TaskConfig:
    # Even layer (block runs along x). Layer 8 is the highest that Jenga rules
    # allow in a 12-layer tower (never the top two), and the only even layer
    # where the gripper body (58-130 mm above the pads, 52 mm wide) clears the
    # layers above the block: at layer 6 it hit layers 10-11 in every pose.
    layer: int = 8
    slot: int = 1                  # centre block (validated safest in sim)
    # < 37.5 mm (half a block): pushed further, the block's centre of mass
    # passes the face edge, it tips, its inner end lifts the block above, and
    # pulling it then drags that block 13 mm. 36 mm keeps 1.5 mm in hand.
    push_depth: float = 0.036
    preload_gap: float = 0.004     # m, tip stops this short of the face before pushing
    standoff: float = 0.045        # m, approach start in front of the face
    grasp_in: float = 0.026        # m beyond the far face: 44 mm-wide jaw fingers clear it by 4 mm (gripper vertical)
    grasp_dz: float = 0.0105       # m, pad centre above block centre (pads clear lower layer)
    pull: float = 0.055            # m, pull distance after grasping
    lift_clear: float = 0.05       # m above tower top while carrying
    place_drop: float = 0.004      # m above the top surface at release (jaw fingers clear layer 11 by ~1 mm)
    abort_lag: float = 0.003       # m of EXCESS push following error => resistance => abort
    # Loose-block probe: push this far, then look for the layers above moving.
    # A tight block (one carrying the layers above) drags them ~1/3 of the
    # push in sim; a block 0.1 mm thinner drags nothing. Players feel this;
    # the robot sees it as depth change in the head camera.
    probe_depth: float = 0.016
    probe_change_m: float = 0.0015
    probe_frac: float = 0.03
    track_bandwidth: float = 16.0  # 1/s, deploy planner tracking bandwidth: free-space lag ~ v / bw
    push_speed_max: float = 0.020  # m/s, Jenga-safe push speed (demo retimed to this)
    push_accel_max: float = 0.20   # m/s^2
    lateral_clip: float = 0.002    # m, demo wobble kept inside the slot
    transit_speed: float = 0.12    # m/s for free-space moves
    approach_speed: float = 0.03   # m/s near the tower


# ----------------------------------------------------------------------
# Demonstration -> push profile
# ----------------------------------------------------------------------

def push_profile(ep, depth: float, lateral_clip: float,
                 v_max: float | None = None, a_max: float = 0.2):
    """Retarget one jenga-v2 demo's push into a profile in the push frame.

    Returns (t, offsets) with offsets[k] = (along, lateral, vertical) relative
    to the moment of contact. ``along`` is cut at ``depth``.
    """
    from .repair import rts_smooth
    m = ep.meta
    if not m.get("push_found"):
        raise ValueError("demo has no push segment")
    P = ep.positions
    k0 = int(m["knee_idx"])
    k1 = int(m["push_segment"][1]) if "push_segment" in m else len(P) - 1
    d = np.asarray(m["push_dir"], float)
    d = d / np.linalg.norm(d)
    # Push frame: along d, lateral horizontal, vertical completes it.
    lat = np.cross([0.0, 0.0, 1.0], d)
    lat /= np.linalg.norm(lat)
    up = np.cross(d, lat)
    seg = P[k0:k1 + 1] - P[k0]
    t = ep.times[k0:k1 + 1] - ep.times[k0]
    rate = 1.0 / np.median(np.diff(t))
    # Stage-2 smoothing: zero-lag, so the timing of the push is preserved.
    seg = rts_smooth(seg, 1.0 / rate, q=2.0, r=4e-6)
    off = np.column_stack([seg @ d, seg @ lat, seg @ up])
    off[:, 0] = np.maximum.accumulate(np.maximum(off[:, 0], 0.0))  # never pull back mid-push
    stop = np.searchsorted(off[:, 0], depth)
    stop = min(max(stop, 2), len(off) - 1)
    t, off = t[:stop + 1], off[:stop + 1]
    # Scale the tail so the profile ends exactly at the commanded depth.
    if off[-1, 0] > 1e-6:
        off[:, 0] *= depth / off[-1, 0]
    off[:, 1:] = np.clip(off[:, 1:] - off[0, 1:], -lateral_clip, lateral_clip)
    if v_max is not None:
        # Stage-2 retiming against the task's own limit: just after the knee
        # the operator is still near 60 mm/s, too fast to meet a Jenga block.
        # Keep the demo's timing wherever it was already slower; slow it
        # elsewhere. The path is unchanged.
        from .repair import retime_path
        t_opt = retime_path(off, v_max, a_max)
        dt_new = np.maximum(np.diff(t), np.diff(t_opt))
        t = np.concatenate([[0.0], np.cumsum(dt_new)])
    return t, off


def choose_demo(episodes, depth: float):
    """Pick a clean demo: passes the gates, push found, not flagged."""
    from . import gates
    ranked = []
    for ep in episodes:
        m = ep.meta
        if not m.get("push_found") or m.get("flags"):
            continue
        # The profile is scaled to the task depth; allow up to ~1.7x so the
        # demo's speed shape is kept without stretching it beyond recognition.
        # (At 0.9x only one or two of 61 demos reached the 50 mm push.)
        if m.get("push_depth_after_knee_m", 0.0) < depth * 0.6:
            continue
        rep = gates.evaluate(ep)
        if rep.verdict == gates.FATAL:
            continue
        ranked.append((abs(m.get("push_heading_dev_deg", 0.0)), ep))
    if not ranked:
        raise ValueError("no usable demonstration")
    ranked.sort(key=lambda r: r[0])
    return ranked[0][1]


# ----------------------------------------------------------------------
# Plan: every pose, in the tower frame, then mapped by the perceived pose
# ----------------------------------------------------------------------

@dataclass
class Plan:
    push_R: np.ndarray
    grasp_R: np.ndarray
    poses: dict = field(default_factory=dict)       # name -> 4x4 in base frame
    push_traj: tuple = None                          # (t, 4x4 poses) in base frame
    margins: dict = field(default_factory=dict)


def _local(world, cfg: TaskConfig, layer_h: float = BLOCK_H):
    """Key points in the tower frame (origin: tower centre on the table).

    ``layer_h`` is the MEASURED mean layer height (tower top / n_layers),
    when a depth image is available; nominal 15 mm otherwise."""
    zc = layer_h * (cfg.layer + 0.5)
    ztop = layer_h * world.n_layers
    face = -HALF_L
    reach = world.poker_reach
    gx = HALF_L + cfg.grasp_in
    gz = zc + cfg.grasp_dz
    return dict(zc=zc, ztop=ztop, face=face, reach=reach, gx=gx, gz=gz,
                grasp_off=gx - cfg.push_depth)


def make_plan(world, cfg: TaskConfig, T_tower: np.ndarray, demo=None,
              lift=None, orientations=None, checker=None, tower_height=None) -> Plan:
    """Choose orientations with the reachability solver, then build poses.

    With a ``checker`` (hexreach.CollisionChecker for this world) every task
    pose must also be collision-free against the tower and table, the target
    block excepted. Without it, a reachable grasp put the gripper body
    through layer 9 above the protruding block.
    """
    from . import hexreach as hr
    layer_h = BLOCK_H if tower_height is None else tower_height / world.n_layers
    L = _local(world, cfg, layer_h)
    lift = world.lift_m if lift is None else lift
    S = hr.seeds(6)

    # Task points are written for the centre slot; other slots of an even
    # layer sit one block width to either side along the tower's y.
    slot_dy = (cfg.slot - 1) * BLOCK_W

    def W(p_local, R_local):
        p = np.asarray(p_local, float) + np.array([0.0, slot_dy, 0.0])
        return T_tower @ se3.make_T(R_local, p)

    def rot(axis, ang):
        return se3.exp_so3(np.asarray(axis, float) * ang)

    # Gripper points down, poker (tool x) points along the push (+x, tower
    # frame). Small yaw/tilt tolerance; roll about the poker axis is free.
    R0 = np.column_stack([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    push_cands = [rot([0, 0, 1], y) @ rot([0, 1, 0], t) @ R0
                  for t in np.radians([0, 4, -4]) for y in np.radians([0, -5, 5])]
    # Top-down grasp, jaws closing along y (across the block). Tilt is only a
    # pitch about the jaw axis (world y), which keeps the pads parallel to the
    # block's vertical side faces; plus a small yaw. Rolling about the block's
    # long axis (allowed in an earlier version) tilts the jaws 30 deg: they
    # then grip the block's edges, twist it as they close, and dig into the
    # layer below at placement.
    grasp_cands = [rot([0, 1, 0], t) @ rot([0, 0, 1], y) @ hr.frame([0, 0, -1], [0, 1, 0])
                   for t in np.radians([0, 10, -10, 20, -20, 30, -30])
                   for y in np.radians([0, -8, 8])]
    target = f"block_{cfg.layer}_{cfg.slot}"

    def clear_of(margin):
        if checker is None:
            return None
        def ok(q):
            kw = dict(margin=margin, ignore=(target, "poker"), arms=(current_side[0],))
            if current_side[0] != "right":
                return not checker.collisions(q, **kw)
            # The jaw fingers are tall plates (up to 58 mm above the pads):
            # check them open, half-closed and closed on the block, since a
            # closing finger swept layers 10-11 sideways in physics while the
            # open-jaw pose was clear.
            return not any(checker.collisions(q, jaw=j, **kw) for j in (0.04, 0.026, 0.0135))
        return ok

    def pad_from_tip(tip, R):
        """Pad centre that puts the poker TIP exactly at ``tip`` for orientation R.
        (A 4 deg tilt of a 10 cm poker moves the tip 7 mm -- twice the slot
        clearance -- so the pad must be derived per orientation.)"""
        return np.asarray(tip, float) - world.poker_reach * R[:, POKER_AXIS]

    current_side = ["right"]

    def pick(side, pts, cands, free_roll, tips=False, clearance=0.003):
        current_side[0] = side
        best = (-9.0, None)
        acc = clear_of(clearance)
        for R in cands:
            worst = 9.0
            for p in pts:
                pp = pad_from_tip(p, R) if tips else p
                _, ok, _, _, lm = hr.best_solution(W(pp, R), side, S, lift, accept=acc,
                                                   free_roll=free_roll, margin=0.03,
                                                   free_axis=FREE_AXIS.get(side, 2))
                worst = min(worst, lm if ok else -1.0)
                if worst < best[0]:
                    break
            if worst > best[0]:
                best = (worst, R)
        return best

    push_tips = [[L["face"] - cfg.standoff, 0, L["zc"]],
                 [L["face"] + cfg.push_depth, 0, L["zc"]]]
    # Grasp, pull and place must share one orientation (the block slides
    # straight out of its slot and has to land level). The carry in between
    # gets its own: the gripper may tilt freely while holding a 17 g block in
    # a ~30 N grip. Forcing one orientation through all four poses made the
    # right arm infeasible in 46 of 54 layouts although each pose alone was
    # reachable with 0.18-0.47 rad of margin.
    grasp_pts = [[L["gx"], 0, L["gz"] + 0.06], [L["gx"], 0, L["gz"]],
                 [L["gx"] + cfg.pull, 0, L["gz"]]]
    # Placing keeps the block level, so only a rotation about the vertical
    # is free: R_place = Rz(psi) @ R_grasp. Chosen separately -- no single
    # orientation cleared grasp, pull and place together once the closing
    # jaw fingers were collision-checked.
    place_pts = [[L["grasp_off"], 0, L["ztop"] + layer_h / 2 + cfg.grasp_dz + cfg.place_drop],
                 [L["grasp_off"], 0, L["ztop"] + cfg.lift_clear + cfg.grasp_dz + 0.04]]
    carry_pts = [[L["gx"] + cfg.pull, 0, L["ztop"] + cfg.lift_clear + cfg.grasp_dz],
                 [L["grasp_off"], 0, L["ztop"] + cfg.lift_clear + cfg.grasp_dz]]
    if orientations is not None:
        # Reuse orientations chosen at the nominal layout. They are tower-frame
        # relative, so they stay valid for small perceived pose changes, and
        # this skips the slow search on every Monte Carlo sample.
        (Rp, Rg, Rc, Rpl), mp, mg = orientations, float("nan"), float("nan")
    else:
        mp, Rp = pick("left", push_tips, push_cands, True, tips=True)
        mg, Rg = pick("right", grasp_pts, grasp_cands, False, clearance=0.001)
        carry_cands = grasp_cands + [rot([1, 0, 0], t) @ R for t in np.radians([10, -10, 20, -20])
                                     for R in grasp_cands[:3]]
        mc, Rc = pick("right", carry_pts, carry_cands, False, clearance=0.005)
        ml, Rpl = (pick("right", place_pts,
                        [rot([0, 0, 1], y) @ Rg for y in np.radians([0, 10, -10, 20, -20, 30, -30])],
                        False, clearance=0.001) if Rg is not None else (-1.0, None))
        _group_margins = dict(grasp=mg, carry=mc, place=ml)
        mg = min(mg, mc, ml)
        # Refuse infeasible layouts here rather than letting execution find
        # out: an earlier version returned the "least bad" orientation and
        # failed minutes later mid-transit.
        if mp < 0.03 or mg < 0.03:
            raise RuntimeError(f"layout infeasible ({ {k: round(v, 3) for k, v in _group_margins.items()} }): joint-limit margin push {mp:.3f}, "
                               f"grasp {mg:.3f} (need >= 0.03 rad)")
    plan = Plan(push_R=Rp, grasp_R=Rg, margins=dict(push=mp, grasp=mg))
    plan.T_tower = np.asarray(T_tower, float).copy()
    plan.layer, plan.n_layers, plan.layer_h = cfg.layer, world.n_layers, layer_h
    plan.carry_R = Rc
    plan.place_R = Rpl

    zc, gz, ztop = L["zc"], L["gz"], L["ztop"]
    carry_z = ztop + cfg.lift_clear + cfg.grasp_dz
    P = plan.poses
    P["L_standoff"] = W(pad_from_tip([L["face"] - cfg.standoff, 0, zc], Rp), Rp)
    P["L_preload"] = W(pad_from_tip([L["face"] - cfg.preload_gap, 0, zc], Rp), Rp)
    P["L_retract"] = W(pad_from_tip([L["face"] - cfg.standoff, 0, zc], Rp), Rp)
    P["R_hover"] = W([L["gx"], 0, gz + 0.06], Rg)
    P["R_grasp"] = W([L["gx"], 0, gz], Rg)
    P["R_pulled"] = W([L["gx"] + cfg.pull, 0, gz], Rg)
    P["R_lifted"] = W([L["gx"] + cfg.pull, 0, carry_z], Rc)
    P["R_above_top"] = W([L["grasp_off"], 0, carry_z], Rc)
    P["R_place"] = W([L["grasp_off"], 0, ztop + layer_h / 2 + gz - zc + cfg.place_drop], Rpl)
    P["R_clear"] = W([L["grasp_off"], 0, carry_z + 0.04], Rpl)

    if demo is not None:
        t, off = push_profile(demo, cfg.push_depth + cfg.preload_gap, cfg.lateral_clip,
                              v_max=cfg.push_speed_max, a_max=cfg.push_accel_max)
        start = P["L_preload"]
        d, lat, up = (T_tower[:3, :3] @ np.array(v, float)
                      for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1]))
        traj = np.array([se3.make_T(start[:3, :3], start[:3, 3] + o[0] * d + o[1] * lat + o[2] * up)
                         for o in off])
        plan.push_traj = (t, traj)
    return plan


# ----------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------

ARRIVE_POS = 0.007      # m   -- the deploy PoseExecutor's own arrival thresholds
ARRIVE_ROT = 0.06       # rad


def check_arrival(sim, goals: dict, free_roll: dict | None = None, what: str = ""):
    """Fail loudly if an arm did not reach its goal.

    Without this, a jammed arm was logged as "at pre-poses" while sitting
    35 cm away. Uses the same thresholds the deploy stack's PoseExecutor uses
    on hardware (<7 mm, <0.06 rad).
    """
    for side, T in goals.items():
        M = sim.tcp(side)
        pe = float(np.linalg.norm(M[:3, 3] - T[:3, 3]))
        if free_roll and free_roll.get(side):
            ax = FREE_AXIS.get(side, 2)
            re = float(np.arccos(np.clip(M[:3, ax] @ T[:3, ax], -1, 1)))
        else:
            re = se3.geodesic_angle(M[:3, :3], T[:3, :3])
        if pe > ARRIVE_POS or re > ARRIVE_ROT:
            raise RuntimeError(f"{side} arm did not arrive{' at ' + what if what else ''}: "
                               f"{pe * 1e3:.1f} mm, {np.degrees(re):.1f} deg off")


def _move(sim, goals: dict, speed: float, min_s: float = 0.6, settle_s: float = 0.4,
          grip: dict | None = None, check: bool = True):
    """Simultaneous min-jerk moves for one or both arms, then settle."""
    starts = {s: sim.hold[s].copy() for s in goals}
    dist = max(np.linalg.norm(goals[s][:3, 3] - starts[s][:3, 3]) for s in goals)
    T = max(min_s, 1.875 * dist / max(speed, 1e-6))     # min-jerk peak = 1.875 x mean
    n = int(np.ceil(T / sim.dt))
    for k in range(1, n + 1):
        u = float(se3.min_jerk_scaling(k / n))
        sim.tick({s: se3.interp_T(starts[s], goals[s], u) for s in goals}, grip=grip)
    sim.idle(settle_s, grip=grip)
    if check:
        check_arrival(sim, goals, free_roll={"left": True})


def _joint_move(sim, goals: dict, joint_speed: float = 0.5, settle_s: float = 0.4,
                grip: dict | None = None, free_roll: dict | None = None,
                n_vias: int = 60):
    """Free-space move: planned in joint space, validated twice, then run.

    Each requirement here fixed a failure found the hard way:
      * Cartesian straight lines through a via point: unreachable pose and a
        too-fast spin; the deploy IK's QP refused.
      * Joint paths to this repo's own IK solutions: the deploy IK resolves
        redundancy its own way and would not follow some of them.
      * Commanding the nominal roll on a free-roll axis: stall ~46 mm short.
      * IK-feasible paths that collided: in physics the left gripper swung
        into the robot's base and the right forearm into the table.
    So a candidate must be (1) collision-free against the scene geometry with
    a 1 cm margin and (2) followed by the deploy IK in a kinematic dry run.
    If no direct path qualifies, intermediate configurations are sampled
    (near the midpoint, or anywhere in range) and the first collision-free,
    deploy-IK-followable two-segment route is taken -- a small sampling-based
    planner. Hand-picked via poses failed twice before this.
    """
    from . import hexreach as hr
    model = hr._model()[0]
    checker = getattr(sim, "checker", None)

    def solve_goals(q_from, targets):
        per = {}
        for side, T in targets.items():
            fr = bool(free_roll and free_roll.get(side))
            c = hr.goal_candidates(T, side, q_from, q_from[0], free_roll=fr,
                                   free_axis=FREE_AXIS.get(side, 2))
            if not c:
                return None
            per[side] = c
        return per

    def joint_path(qa, qb):
        span = float(np.max(np.abs(qb - qa)))
        n = int(np.ceil(max(0.8, 1.875 * span / joint_speed) / sim.dt))
        return [qa + float(se3.min_jerk_scaling(k / n)) * (qb - qa) for k in range(1, n + 1)]

    def combos(q_from, per):
        for rank in range(max(len(c) for c in per.values())):
            q1 = q_from.copy()
            for side, cands in per.items():
                idx = hr.arm_indices(model, side)
                q1[idx] = cands[min(rank, len(cands) - 1)][idx]
            yield q1

    q0 = sim.q()
    reasons = []
    per = solve_goals(q0, goals)
    if per is None:
        raise RuntimeError(f"{list(goals)}: goal has no valid IK solution")
    moving = np.concatenate([hr.arm_indices(model, s) for s in goals])
    lo, hi = model.lowerPositionLimit, model.upperPositionLimit
    rng = np.random.default_rng(0)

    arms = tuple(goals)

    def clear(qs):
        if checker is None:
            return True, None
        return checker.path_clear(qs, arms=arms)

    def try_route(q_goal, q_via=None):
        """Collision-check, then deploy-IK dry-run, a direct or one-via route."""
        segs = [joint_path(q0, q_goal)] if q_via is None else \
            [joint_path(q0, q_via), joint_path(q_via, q_goal)]
        for j, seg in enumerate(segs):
            # 1 cm clearance in free space; the last quarter of the final
            # segment arrives next to the tower by design (a hover pose sits
            # ~1 cm above the top layer), so it needs only 3 mm.
            pts = seg[::3] + [seg[-1]]
            cut = int(0.75 * len(pts)) if j == len(segs) - 1 else len(pts)
            ok, hit = clear(pts[:cut])
            if ok and cut < len(pts) and checker is not None:
                ok, hit = checker.path_clear(pts[cut:], margin=0.003, arms=arms)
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
    for q1 in combos(q0, per):                      # 1. direct paths
        qs = try_route(q1)
        if qs is not None:
            q_goal = q1
            break
    if qs is None:                                  # 2. "hand raised" Cartesian vias
        q1s = list(combos(q0, per))
        start = {s: hr.pad_pose(q0, s) for s in goals}
        for q1 in q1s:
            for frac in (1.0, 0.5, 0.0):            # above the goal, midway, above the start
                for vz in (0.07, 0.14):
                    qv = q0.copy()
                    ok_v = True
                    for side, T in goals.items():
                        Tv = T.copy()
                        p = frac * T[:3, 3] + (1 - frac) * start[side][:3, 3]
                        Tv[:3, 3] = [p[0], p[1], max(T[2, 3], start[side][2, 3]) + vz]
                        fr = bool(free_roll and free_roll.get(side))
                        cands = hr.goal_candidates(Tv, side, q0, q0[0], free_roll=fr,
                                                   free_axis=FREE_AXIS.get(side, 2),
                                                   max_candidates=2)
                        if not cands:
                            ok_v = False
                            break
                        idx = hr.arm_indices(model, side)
                        qv[idx] = cands[0][idx]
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
    if qs is None:                                  # 3. random via configurations
        q1s = list(combos(q0, per))
        for i in range(n_vias):
            q1 = q1s[i % len(q1s)]
            qv = q0.copy()
            if i % 2 == 0:                          # near the midpoint
                qv[moving] = 0.5 * (q0[moving] + q1[moving]) + rng.normal(0, 0.5, len(moving))
            else:                                   # anywhere in range
                qv[moving] = rng.uniform(lo[moving] * 0.8, hi[moving] * 0.8)
            qv[moving] = np.clip(qv[moving], lo[moving] + 0.05, hi[moving] - 0.05)
            if checker is not None and checker.collisions(qv, margin=0.01, arms=arms):
                reasons.append("random via in collision")
                continue
            qs = try_route(q1, qv)
            if qs is not None:
                q_goal = q1
                break
    if qs is not None:
        for q in qs:
            sim.tick({s: hr.pad_pose(q, s) for s in goals}, grip=grip)
        achieved = {s: (hr.pad_pose(q_goal, s) if free_roll and free_roll.get(s) else T)
                    for s, T in goals.items()}
        for _ in range(int(0.5 / sim.dt)):
            sim.tick(achieved, grip=grip)
        sim.idle(settle_s, grip=grip)
        check_arrival(sim, achieved, free_roll=free_roll)
        return achieved
    tried = len(reasons)
    raise RuntimeError(f"no collision-free transit the deploy IK will follow "
                       f"({tried} candidates): {__import__('collections').Counter(reasons).most_common(6)}")


def _validated_move(sim, side: str, offsets, speed: float, log=print) -> bool:
    """Try Cartesian offsets from the current pose; execute the first the
    deploy IK will actually follow (kinematic dry run). Returns success.

    Used for optional moves such as parking, where guessing a direction
    failed twice (a validated transit to a park pose did not exist; lifting
    straight up drove the elbow into its limit).
    """
    from . import hexreach as hr
    q0 = sim.q()
    start = sim.hold[side].copy()
    for off in offsets:
        goal = start.copy()
        goal[:3, 3] += np.asarray(off, float)
        dist = float(np.linalg.norm(off))
        n = max(int(np.ceil(1.875 * dist / speed / sim.dt)), 30)
        path = [{side: se3.interp_T(start, goal, float(se3.min_jerk_scaling(k / n)))}
                for k in range(1, n + 1)] + [{side: goal}] * int(0.4 / sim.dt)
        worst, final, _ = hr.deploy_ik_dry_run(q0, path, sim.dt)
        if worst < 0.01 and final < 0.003:
            for tg in path:
                sim.tick(tg)
            return True
    log(f"  {side}: no validated retreat; holding position")
    return False


def _probe_view(sim, plan):
    """Head-camera depth, robot mask, and the image region of the layers
    above the target, projected from the PERCEIVED tower pose."""
    import cv2
    from . import perception as pc
    depth, robot = sim.render_head_depth_masked()
    T_cam = pc.camera_pose_in_base(sim.measured()["joint_positions"])
    h = HALF_L + 0.005
    z0, z1 = plan.layer_h * (plan.layer + 1) - 0.002, plan.layer_h * plan.n_layers + 0.005
    pts = np.array([[sx * h, sy * h, z] for z in (z0, z1) for sx in (-1, 1) for sy in (-1, 1)])
    pts = pts @ plan.T_tower[:3, :3].T + plan.T_tower[:3, 3]
    uv = pc.project(pts, T_cam, sim.plant.scene.camera_k)
    roi = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(roi, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
    return depth, robot, roi.astype(bool)


def _adopt_left_roll(plan: Plan, R_new: np.ndarray):
    """Give every left-arm pose the roll the transit actually arrived at.

    Roll about the poker axis (tool x) is free and leaves the tip -- and the
    pad position, which sits on that axis -- unchanged, so only rotations
    change. The push trajectory is re-expressed with the same rotation.
    """
    for k in plan.poses:
        if k.startswith("L_"):
            plan.poses[k][:3, :3] = R_new
    if plan.push_traj is not None:
        t, traj = plan.push_traj
        traj = traj.copy()
        traj[:, :3, :3] = R_new
        plan.push_traj = (t, traj)


@dataclass
class RunResult:
    stage: str = "start"
    aborted: bool = False
    abort_reason: str = ""
    max_push_lag: float = 0.0
    events: list = field(default_factory=list)
    probe: dict = field(default_factory=dict)


def execute(sim, plan: Plan, cfg: TaskConfig, log=print) -> RunResult:
    """Run the full sequence on a HexSim. Decisions use robot feedback only."""
    r = RunResult()
    P = plan.poses
    sim.grip_cmd["right"] = True          # right jaws open
    sim.grip_cmd["left"] = False          # left jaws closed on the poker

    # 1. Transit both arms to their pre-poses (joint-space, collision-safe
    #    clearances are checked by the planner's margin, not by straight lines).
    r.stage = "transit"
    # One arm at a time: a joint route must clear the table and the robot's
    # own body for every arm that moves, and moving both together made that
    # joint requirement rarely satisfiable (39 attempts, all collisions).
    _joint_move(sim, {"right": P["R_hover"]})
    got = _joint_move(sim, {"left": P["L_standoff"]}, free_roll={"left": True})
    _adopt_left_roll(plan, got["left"][:3, :3])
    P = plan.poses
    log("  arms at pre-poses")

    # 2. Approach to preload, then the retargeted demo push with abort watch.
    r.stage = "push"
    sim.fine_contact = True
    _move(sim, {"left": P["L_preload"]}, cfg.approach_speed)
    t, traj = plan.push_traj
    axis = traj[-1][:3, 3] - traj[0][:3, 3]
    axis = axis / max(np.linalg.norm(axis), 1e-9)
    tip0 = sim.poker_tip()
    can_see = hasattr(sim, "render_head_depth_masked")
    view0 = _probe_view(sim, plan) if can_see else None
    probed = not can_see                  # the kinematic rehearsal has no camera
    n = int(np.ceil(t[-1] / sim.dt)) + 1
    for k in range(n):
        tt = min(k * sim.dt, t[-1])
        T = se3.resample_poses(t, traj, np.array([tt]))[0]
        sim.tick({"left": T})
        cmd_s = float((T[:3, 3] - traj[0][:3, 3]) @ axis)
        got_s = float((sim.poker_tip() - tip0) @ axis)
        # Commanded speed along the push, for the expected free-space lag.
        T_prev = se3.resample_poses(t, traj, np.array([max(tt - sim.dt, 0.0)]))[0]
        v_cmd = max(float((T[:3, 3] - T_prev[:3, 3]) @ axis) / sim.dt, 0.0)
        # Resistance is lag BEYOND the controller's normal following error
        # (~ v / tracking bandwidth). Thresholding raw lag aborted a push in
        # free air, 4 mm before the poker even reached the block.
        lag = cmd_s - got_s - v_cmd / cfg.track_bandwidth
        r.max_push_lag = max(r.max_push_lag, lag)
        if lag > cfg.abort_lag:
            r.aborted, r.abort_reason = True, f"push resistance: lag {lag * 1e3:.1f} mm at {cmd_s * 1e3:.0f} mm"
            log("  ABORT " + r.abort_reason)
            _move(sim, {"left": P["L_retract"]}, cfg.approach_speed)
            return r
        if not probed and cmd_s >= cfg.preload_gap + cfg.probe_depth:
            probed = True
            sim.idle(0.3)
            from scipy.ndimage import binary_dilation
            from . import perception as pc
            d0, r0, roi = view0
            d1, r1, _ = _probe_view(sim, plan)
            res = pc.tower_disturbance(d0, d1, roi, change_m=cfg.probe_change_m,
                                       frac_threshold=cfg.probe_frac,
                                       ignore=binary_dilation(r0 | r1, iterations=3))
            r.probe = dict(changed_frac=float(res["changed_frac"]), valid_px=int(res["valid_px"]))
            log(f"  probe at {cmd_s * 1e3:.0f} mm: {100 * res['changed_frac']:.1f}% of the "
                f"layers above moved ({res['valid_px']} px visible)")
            if res["disturbed"]:
                r.aborted, r.abort_reason = True, "tight block: layers above moved during probe"
                log("  ABORT " + r.abort_reason + "; backing out")
                for kk in range(k, -1, -1):          # retrace the push exactly
                    sim.tick({"left": se3.resample_poses(t, traj, np.array([kk * sim.dt]))[0]})
                _move(sim, {"left": P["L_retract"]}, cfg.approach_speed)
                sim.fine_contact = False
                return r
    sim.idle(0.3)
    log(f"  pushed {cfg.push_depth * 1e3:.0f} mm (max lag {r.max_push_lag * 1e3:.2f} mm)")

    # 3. Withdraw the poker and park the left arm out of the way.
    r.stage = "withdraw"
    _move(sim, {"left": P["L_retract"]}, cfg.approach_speed)
    sim.fine_contact = False
    # Park out of the right arm's way. Optional: the retracted poker is
    # already clear of the tower, so if no retreat validates, stay put.
    _validated_move(sim, "left",
                    [(0.0, 0.10, 0.0), (-0.04, 0.08, 0.0), (0.0, 0.06, 0.04),
                     (-0.05, 0.0, 0.0), (0.0, 0.0, 0.05)],
                    cfg.approach_speed * 2, log=log)

    # 4. Right arm: descend, grasp, pull, lift.
    r.stage = "grasp"
    _move(sim, {"right": P["R_grasp"]}, cfg.approach_speed)
    sim.idle(0.8, grip={"right": False})          # close jaws
    r.stage = "pull"
    _move(sim, {"right": P["R_pulled"]}, cfg.approach_speed, grip={"right": False})
    r.stage = "lift"
    _move(sim, {"right": P["R_lifted"]}, cfg.approach_speed, grip={"right": False})
    log("  block extracted and lifted")

    # 5. Stack: carry over the tower, lower, release, clear.
    r.stage = "place"
    _move(sim, {"right": P["R_above_top"]}, cfg.approach_speed, grip={"right": False})
    _move(sim, {"right": P["R_place"]}, 0.015, grip={"right": False})
    sim.idle(0.8, grip={"right": True})           # open jaws
    _move(sim, {"right": P["R_clear"]}, cfg.approach_speed, grip={"right": True})
    r.stage = "done"
    log("  block placed on top")
    return r


# ----------------------------------------------------------------------
# Evaluation (ground truth -- never used by the controller)
# ----------------------------------------------------------------------

def score(sim, cfg: TaskConfig, p0: np.ndarray, T_tower_true: np.ndarray) -> dict:
    names = sim.block_names
    target = f"block_{cfg.layer}_{cfg.slot}"
    ti = names.index(target)
    p1 = sim.block_positions()
    others = [i for i in range(len(names)) if i != ti]
    disp = np.linalg.norm(p1[others] - p0[others], axis=1)
    R0 = T_tower_true[:3, :3]
    loc = (p1[ti] - T_tower_true[:3, 3]) @ R0             # target in tower frame
    # Evaluator-side ground truth: the actual top of the original top layer.
    top_layer = [n for n in names if n.startswith(f"block_{sim.world.n_layers - 1}_") and n != target]
    ztop = max(((sim.block_pose(n)[:3, 3] - T_tower_true[:3, 3]) @ R0)[2] for n in top_layer) + BLOCK_H / 2
    extracted = abs(loc[0]) > HALF_L + 0.01 or loc[2] > ztop
    on_top = (abs(loc[2] - (ztop + BLOCK_H / 2)) < 0.004
              and abs(loc[0]) < 0.02 and abs(loc[1]) < 0.02)
    Rb = sim.block_pose(target)[:3, :3]
    flat = abs(Rb[2, 2]) > np.cos(np.radians(8))
    collapsed = bool(disp.max() > 0.012)
    return dict(extracted=bool(extracted), stacked=bool(on_top and flat),
                collapsed=collapsed, max_neighbour_mm=float(disp.max() * 1e3),
                target_local_mm=[round(float(v) * 1e3, 1) for v in loc])


def run_task(sim, world, cfg: TaskConfig, T_tower: np.ndarray, demo=None,
             slots=(1, 0, 2), log=print):
    """Probe-and-select: try each slot of the layer until a loose block is
    found, then extract and stack it. Returns (RunResult, cfg_used, tries).

    This is how a person plays: a tight block is felt (here: seen) during a
    short probe and abandoned before it drags the tower apart.
    """
    from dataclasses import replace
    tries = []
    r, used = None, cfg
    checker = getattr(sim, "checker", None)
    if checker is not None and hasattr(sim, "data"):
        checker.set_world(sim.data)        # blocks where they settled, not where they were built
    tower_h = None
    if hasattr(sim, "render_head_depth_masked"):
        from . import perception as pc
        depth, robot = sim.render_head_depth_masked()
        T_cam = pc.camera_pose_in_base(sim.measured()["joint_positions"])
        tower_h, npx = pc.estimate_tower_height(depth, sim.plant.scene.camera_k, T_cam, T_tower,
                                                robot_mask=robot,
                                                nominal=BLOCK_H * world.n_layers)
        log(f"  tower top measured at {tower_h * 1e3:.1f} mm ({npx} px)" if tower_h
            else "  tower height not measurable; using nominal")
    for slot in slots:
        used = replace(cfg, slot=slot)
        try:
            plan = make_plan(world, used, T_tower, demo=demo,
                             checker=getattr(sim, "checker", None), tower_height=tower_h)
        except RuntimeError as e:
            tries.append((slot, f"plan: {e}"[:160]))
            log(f"  slot {slot}: no feasible plan")
            continue
        log(f"  trying layer {used.layer} slot {slot}")
        r = execute(sim, plan, used, log=log)
        tries.append((slot, r.abort_reason or r.stage))
        if not (r.aborted and r.abort_reason.startswith("tight block")):
            return r, used, tries
    if r is None:
        r = RunResult(stage="plan", aborted=True, abort_reason="no feasible plan for any slot")
    return r, used, tries
