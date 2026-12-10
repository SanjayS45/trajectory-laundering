"""Unscrew the water-bottle cap on the simulated Hexfellow, end to end.

    OMP_NUM_THREADS=1 PYTHONPATH=. external/hexfellow-deploy-106/.venv/bin/python run_bottle_task.py
    ... run_bottle_task.py --n 5            # plus 5 randomized worlds
    ... run_bottle_task.py --kinematic      # deploy-IK rehearsal only (no physics)

Writes results/bottle_task/summary.json and one JSON per run. The bottle pose
comes from the head camera (perception.estimate_bottle_pose) when that
exists; otherwise ground truth is used and every record says so under
``bottle_pose_source``. One HexSim at a time (each build is ~100 MB on disk).
"""

import argparse
import json
import time
import traceback
from dataclasses import fields, replace
from pathlib import Path

import trajlaunder  # noqa: F401  (pins numerical threads before numpy loads)
import numpy as np

from trajlaunder import bottle_task as bt
from trajlaunder import hexreach as hr
from trajlaunder import hexsim

OUT = Path("results/bottle_task")


def randomized_world(base, rng):
    """Perturb whatever bottle-world fields this hexsim version has."""
    names = {f.name for f in fields(base)}
    ch = {}
    if "bottle_xy" in names:
        x, y = base.bottle_xy
        ch["bottle_xy"] = (x + rng.uniform(-0.02, 0.02), y + rng.uniform(-0.03, 0.03))
    if "bottle_yaw" in names:
        ch["bottle_yaw"] = float(rng.uniform(-np.pi, np.pi))
    if "bottle_mass" in names:
        ch["bottle_mass"] = float(base.bottle_mass * rng.uniform(0.7, 1.3))
    if "cap_friction" in names:
        ch["cap_friction"] = float(base.cap_friction * rng.uniform(0.7, 1.3))
    ch["table_top_z"] = float(base.table_top_z + rng.uniform(-0.01, 0.01))
    if "seed" in names:
        ch["seed"] = int(rng.integers(1 << 30))
    return replace(base, **ch)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.round(5).tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def run_one(world, cfg, kinematic=False, log=print):
    t0 = time.time()
    rec = dict(world={f.name: getattr(world, f.name) for f in fields(world)},
               config={f.name: getattr(cfg, f.name) for f in fields(cfg)})
    if kinematic:
        if not hasattr(hexsim.HexSim, "cap_turn_angle"):
            # the old scene's collision geometry is a tower where the bottle stands
            hr.checker_for_world = lambda w: None
            rec["collision_checked"] = False
        sim = hr.KinematicSim(world)
        T, src, info = bt.true_bottle_T(world), "ground_truth (kinematic rehearsal: no camera)", {}
        r, plan = bt.run_task(sim, world, cfg, T, log=log)
        rec.update(score=bt.score(sim, r))
    else:
        with hexsim.HexSim(world=world) as sim:
            sim.idle(0.5)
            T, src, info = bt.perceive_bottle(sim, world, log=log)
            r, plan = bt.run_task(sim, world, cfg, T, log=log)
            rec.update(score=bt.score(sim, r))
    rec.update(bottle_pose_source=src, perception=info, T_bottle_used=T,
               physics=not kinematic, has_bottle_scene=hasattr(hexsim.HexSim, "cap_turn_angle"),
               wall_s=round(time.time() - t0, 1))
    if plan is not None:
        rec["plan"] = dict(approach_yaw_deg=round(float(np.degrees(plan.approach[0])), 1),
                           approach_pitch_deg=round(float(np.degrees(plan.approach[1])), 1),
                           twist0_deg=round(float(np.degrees(plan.twist0)), 1),
                           n_strokes=plan.n_strokes, margins=plan.margins)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="randomized worlds after the nominal run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinematic", action="store_true", help="deploy-IK rehearsal, no physics")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = bt.TaskConfig()
    base = hexsim.WorldParams()
    rng = np.random.default_rng(a.seed)
    worlds = [("nominal", base)] + [(f"rand_{i:02d}", randomized_world(base, rng))
                                    for i in range(a.n)]
    if not hasattr(hexsim.HexSim, "cap_turn_angle"):
        print("WARNING: hexsim has no bottle scene yet (no cap_turn_angle); "
              "physics runs cannot score the cap")
    runs = []
    for name, w in worlds:
        print(f"== {name}")
        try:
            rec = run_one(w, cfg, kinematic=a.kinematic)
        except Exception as e:      # noqa: BLE001 -- record and continue
            traceback.print_exc()
            rec = dict(error=f"{type(e).__name__}: {e}"[:400])
        rec["name"] = name
        (OUT / f"{name}{'_kin' if a.kinematic else ''}.json").write_text(
            json.dumps(jsonable(rec), indent=1, default=str))
        print("  score:", jsonable(rec.get("score", rec.get("error"))))
        runs.append(rec)
    sc = [r.get("score", {}) for r in runs]
    summary = dict(
        mode="kinematic" if a.kinematic else "physics",
        has_bottle_scene=hasattr(hexsim.HexSim, "cap_turn_angle"),
        n_runs=len(runs),
        n_success=sum(bool(s.get("success")) for s in sc),
        n_released=sum(bool(s.get("cap_released")) for s in sc),
        n_completed=sum(s.get("stage") == "done" for s in sc),
        bottle_pose_sources=sorted({r.get("bottle_pose_source", "n/a") for r in runs}),
        runs=[dict(name=r["name"], error=r.get("error"),
                   **{k: r.get("score", {}).get(k) for k in
                      ("success", "cap_released", "cap_turn_deg", "cap_above_seat_mm",
                       "strokes", "released_after_stroke", "stage", "abort_reason",
                       "max_tilt_deg", "bottle_tilt_deg")},
                   bottle_pose_source=r.get("bottle_pose_source"),
                   wall_s=r.get("wall_s")) for r in runs])
    path = OUT / ("summary_kinematic.json" if a.kinematic else "summary.json")
    path.write_text(json.dumps(jsonable(summary), indent=1, default=str))
    print(json.dumps(jsonable(summary), indent=1, default=str))


if __name__ == "__main__":
    main()
