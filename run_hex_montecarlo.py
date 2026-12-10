"""Monte Carlo: bimanual Jenga extraction + stacking across randomized worlds.

    external/hexfellow-deploy-106/.venv/bin/python run_hex_montecarlo.py --n 56 --workers 7

"Nearly one-shot on hardware" means: succeeds across the spread of worlds the
real one could be. Each sample draws a perturbed world and robot, locates the
tower through the real perception path (rendered head-camera image -> ArUco ->
tower pose, with a residual camera-calibration error injected), plans from
that estimate, and executes through the Hexfellow deploy IK + MIT servo +
MuJoCo plant. Scoring uses ground truth that the controller never sees.

Outputs results/hexfellow_mc/samples.json and summary.txt.
"""

import trajlaunder  # noqa: F401  (pins numerical threads before numpy loads)

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

OUT = "results/hexfellow_mc"

# Nominal layout -- chosen by the full-task deploy-IK rehearsal search.
NOMINAL = dict(tower_x=0.40, tower_yaw_deg=0.0, lift=0.3, table_z=0.75)


def draw(rng, nominal):
    """One perturbed world + robot + calibration residual."""
    w = dict(
        tower_xy=(nominal["tower_x"] + rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02)),
        tower_yaw=np.radians(nominal["tower_yaw_deg"] + rng.uniform(-5, 5)),
        table_top_z=nominal["table_z"] + rng.uniform(-0.01, 0.01),
        lift_m=nominal["lift"],
        block_friction=rng.uniform(0.30, 0.55),
        block_mass=0.0169 * rng.uniform(0.9, 1.1),
        block_height_sigma=rng.uniform(0.0001, 0.00025),
        seed=int(rng.integers(1 << 30)))
    r = dict(
        joint_damping=rng.uniform(0.0, 2.0),
        joint_friction=rng.uniform(0.0, 0.5),
        joint_armature=rng.uniform(0.0, 0.05),
        mass_scale=rng.uniform(0.9, 1.1),
        encoder_noise=rng.uniform(0.0, 0.001),
        latency_ticks=int(rng.integers(0, 2)),
        grip_force_scale=rng.uniform(0.7, 1.0),
        seed=int(rng.integers(1 << 30)))
    # Residual camera-extrinsic error AFTER the recommended touch calibration.
    c = dict(rot_deg=rng.normal(0, 0.3, 3).tolist(), trans_m=rng.normal(0, 0.002, 3).tolist())
    return w, r, c


def perturb_extrinsic(T, calib):
    from trajlaunder import se3
    dR = se3.exp_so3(np.radians(np.asarray(calib["rot_deg"])))
    E = se3.make_T(dR, np.asarray(calib["trans_m"]))
    return T @ E


def run_one(args):
    import trajlaunder  # noqa: F401
    from trajlaunder import jenga_task as jt, perception as pc, so100, se3
    from trajlaunder.hexsim import HexSim, RobotParams, WorldParams
    idx, w, r, c, layer, orientations = args
    world = WorldParams(**w)   # start_pose defaults to the deploy carry posture
    cfg = jt.TaskConfig(layer=layer)
    rec = dict(i=idx, world=w, robot=r, calib=c, layer=layer)
    t0 = time.time()
    try:
        with HexSim(world=world, robot=RobotParams(**r)) as sim:
            sim.idle(1.0)                      # let the tower seat on its height scatter
            # --- perception, exactly as on hardware --------------------
            T_cam = perturb_extrinsic(
                pc.camera_pose_in_base(sim.measured()["joint_positions"]), c)
            T_est, info = pc.estimate_tower_pose(
                sim.render_head(), sim.plant.scene.camera_k, T_cam,
                marker_offset=world.marker_offset, marker_size=world.marker_size,
                marker_id=world.marker_id, table_z=world.table_top_z)
            cz, sz = np.cos(world.tower_yaw), np.sin(world.tower_yaw)
            T_true = se3.make_T(np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]),
                                [*world.tower_xy, world.table_top_z])
            if T_est is None:
                rec.update(outcome="perception_failed")
                return rec
            rec["perception_err_mm"] = float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3]) * 1e3)
            rec["perception_yaw_err_deg"] = float(np.degrees(
                se3.geodesic_angle(T_est[:3, :3], T_true[:3, :3])))
            # --- plan from the estimate, execute ------------------------
            demo = jt.choose_demo(so100.load_jenga_v2(), cfg.push_depth)
            p0 = sim.block_positions()
            # Probe-and-select, planned from the perceived pose (each sample
            # re-plans; orientations are searched per sample).
            res, used, tries = jt.run_task(sim, world, cfg, T_est, demo=demo,
                                           slots=(1, 0), log=lambda m: None)
            sc = jt.score(sim, used, p0, T_true)
            rec.update(stage=res.stage, aborted=res.aborted, abort_reason=res.abort_reason,
                       max_push_lag_mm=res.max_push_lag * 1e3, slot=used.slot,
                       tries=[list(t) for t in tries], probe=res.probe, **sc)
            rec["outcome"] = ("stacked" if sc["stacked"] else
                              "extracted" if sc["extracted"] else
                              "collapsed" if sc["collapsed"] else
                              "no_loose_block" if res.abort_reason.startswith("tight block") else
                              "aborted" if res.aborted else "failed")
    except Exception as e:  # a crash is a failure mode worth counting, not hiding
        rec.update(outcome="error", error=f"{type(e).__name__}: {str(e)[:200]}")
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=56)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    from trajlaunder import hexreach as hr, jenga_task as jt, so100, se3
    from trajlaunder.hexsim import WorldParams
    # Orientations are chosen once at the nominal layout (the slow search);
    # every sample re-plans its poses from its own perceived tower pose.
    nom = WorldParams(tower_xy=(NOMINAL["tower_x"], 0.0),
                      tower_yaw=np.radians(NOMINAL["tower_yaw_deg"]),
                      table_top_z=NOMINAL["table_z"], lift_m=NOMINAL["lift"])
    cz, sz = np.cos(nom.tower_yaw), np.sin(nom.tower_yaw)
    T_nom = se3.make_T(np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]),
                       [*nom.tower_xy, nom.table_top_z])
    cfg = jt.TaskConfig(layer=a.layer)
    p = jt.make_plan(nom, cfg, T_nom, demo=jt.choose_demo(so100.load_jenga_v2(), cfg.push_depth),
                     checker=hr.checker_for_world(nom))
    orientations = (p.push_R, p.grasp_R, p.carry_R, p.place_R)
    print(f"nominal plan margins {p.margins}")

    rng = np.random.default_rng(a.seed)
    jobs = [(i, *draw(rng, NOMINAL), a.layer, orientations) for i in range(a.n)]
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    recs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for rec in ex.map(run_one, jobs):
            recs.append(rec)
            print(f"  [{len(recs):3d}/{a.n}] {rec['outcome']:17s} "
                  f"{rec.get('error', rec.get('abort_reason', ''))[:80]} ({rec.get('wall_s', 0)}s)",
                  flush=True)
            json.dump(recs, open(os.path.join(OUT, "samples.json"), "w"), indent=1, default=float)

    from collections import Counter
    n = len(recs)
    oc = Counter(r["outcome"] for r in recs)
    lines = [f"Monte Carlo: {n} randomized worlds, layer {a.layer}, {time.time() - t0:.0f}s on {a.workers} workers",
             "", "Outcomes:"]
    for k, v in oc.most_common():
        lines.append(f"  {k:18s} {v:4d}  ({100 * v / n:.0f}%)")
    ext = sum(r.get("extracted", False) for r in recs)
    stk = sum(r.get("stacked", False) for r in recs)
    col = sum(r.get("collapsed", False) for r in recs)
    lines += ["", f"Extraction success: {ext}/{n} ({100 * ext / n:.0f}%)",
              f"Stacking success:   {stk}/{n} ({100 * stk / n:.0f}%)",
              f"Tower collapses:    {col}/{n} ({100 * col / n:.0f}%)"]
    pe = [r["perception_err_mm"] for r in recs if "perception_err_mm" in r]
    if pe:
        lines.append(f"Perception error: median {np.median(pe):.1f} mm, max {np.max(pe):.1f} mm")
    errs = Counter(r.get("error", "")[:70] for r in recs if r["outcome"] == "error")
    if errs:
        lines += ["", "Errors:"] + [f"  {v:3d}  {k}" for k, v in errs.most_common(6)]
    # Sensitivity: which randomized parameter separates success from failure.
    ok = [r for r in recs if r.get("extracted")]
    bad = [r for r in recs if not r.get("extracted")]
    if ok and bad:
        lines += ["", "Parameter means, extracted vs not (sensitivity):"]
        keys = [("world", "block_friction"), ("world", "block_height_sigma"),
                ("robot", "joint_damping"), ("robot", "joint_friction"),
                ("robot", "mass_scale"), ("robot", "encoder_noise"),
                ("robot", "latency_ticks"), ("robot", "grip_force_scale")]
        for grp, k in keys:
            a1 = np.mean([float(r[grp][k]) for r in ok])
            a2 = np.mean([float(r[grp][k]) for r in bad])
            lines.append(f"  {k:20s} {a1:9.4f}  vs {a2:9.4f}")
    text = "\n".join(lines)
    print("\n" + text)
    open(os.path.join(OUT, "summary.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    main()
