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
        # +/-1.5 cm: the hexreach scan found the cap grasp lost toward y=0
        # or x>0.44, so stay near the scanned nominal (0.40, -0.08).
        ch["bottle_xy"] = (x + rng.uniform(-0.015, 0.015), y + rng.uniform(-0.015, 0.015))
    if "bottle_yaw" in names:
        # yaw only rotates the marker about the bottle (the bottle is round);
        # +/-20 deg keeps the marker inside the head camera's view
        ch["bottle_yaw"] = float(rng.uniform(-0.35, 0.35))
    if "bottle_mass" in names:
        ch["bottle_mass"] = float(base.bottle_mass * rng.uniform(0.7, 1.3))
    if "cap_friction" in names:
        ch["cap_friction"] = float(base.cap_friction * rng.uniform(0.7, 1.5))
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


def stiffen_thread(sim, armature=5e-4):
    """DIAGNOSTIC (proposed hexsim fix, applied at runtime, flagged in output).

    With the scene's default constraint softness and the cap hinge's 2e-5
    kg m^2 armature, MuJoCo's frictionloss row on ``cap_turn`` transmits only
    ~0.003-0.01 N m while the cap turns, whatever ``cap_friction`` is: the
    thread torque is effectively absent. A stiff friction row (solref 4 ms,
    solimp 0.99) and 5e-4 armature make it hold exactly ``cap_friction``.
    """
    m, dof = sim.model, sim._dturn
    m.dof_armature[dof] = armature
    m.dof_solimp[dof] = [0.99, 0.999, 0.001, 0.5, 2]
    m.dof_solref[dof] = [0.004, 1]


def run_one(world, cfg, kinematic=False, log=print, stiff=False):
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
            if stiff:
                stiffen_thread(sim)
            sim.idle(0.5)
            T, src, info = bt.perceive_bottle(sim, world, log=log)
            r, plan = bt.run_task(sim, world, cfg, T, log=log)
            rec.update(score=bt.score(sim, r))
    rec.update(stiff_thread_diagnostic=bool(stiff), bottle_pose_source=src, perception=info, T_bottle_used=T,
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
    ap.add_argument("--stiff-thread", action="store_true",
                    help="DIAGNOSTIC: make the cap thread friction actually bite (see stiffen_thread)")
    ap.add_argument("--cap-friction", type=float, default=None, help="override WorldParams.cap_friction")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path_note = bt.align_deploy_paths()
    cfg = bt.TaskConfig()
    base = hexsim.WorldParams()
    if a.cap_friction is not None:
        base = replace(base, cap_friction=a.cap_friction)
    tag = ("_kin" if a.kinematic else "") + ("_stiff" if a.stiff_thread else "") + \
        (f"_fr{a.cap_friction:g}" if a.cap_friction is not None else "")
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
            rec = run_one(w, cfg, kinematic=a.kinematic, stiff=a.stiff_thread)
        except Exception as e:      # noqa: BLE001 -- record and continue
            traceback.print_exc()
            rec = dict(error=f"{type(e).__name__}: {e}"[:400])
        rec["name"] = name
        (OUT / f"{name}{tag}.json").write_text(
            json.dumps(jsonable(rec), indent=1, default=str))
        print("  score:", jsonable(rec.get("score", rec.get("error"))))
        runs.append(rec)
    sc = [r.get("score", {}) for r in runs]
    summary = dict(
        mode="kinematic" if a.kinematic else "physics",
        deploy_path_note=path_note,
        stiff_thread_diagnostic=a.stiff_thread,
        cap_friction_nm=base.cap_friction,
        has_bottle_scene=hasattr(hexsim.HexSim, "cap_turn_angle"),
        n_runs=len(runs),
        n_success=sum(bool(s.get("success")) for s in sc),
        n_released=sum(bool(s.get("cap_released")) for s in sc),
        n_completed=sum(s.get("stage") == "done" for s in sc),
        bottle_pose_sources=sorted({r.get("bottle_pose_source", "n/a") for r in runs}),
        runs=[dict(name=r["name"], error=r.get("error"),
                   **{k: r.get("score", {}).get(k) for k in
                      ("success", "cap_released", "cap_turn_deg", "cap_above_seat_mm",
                       "max_twist_lag_deg",
                       "strokes", "released_after_stroke", "stage", "abort_reason",
                       "max_tilt_deg", "bottle_tilt_deg")},
                   per_stroke_cap_deg=[p.get("cap_turned_deg") for p in
                                       r.get("score", {}).get("per_stroke", [])],
                   bottle_pose_source=r.get("bottle_pose_source"),
                   wall_s=r.get("wall_s")) for r in runs])
    path = OUT / f"summary{tag}.json"
    path.write_text(json.dumps(jsonable(summary), indent=1, default=str))
    print(json.dumps(jsonable(summary), indent=1, default=str))


if __name__ == "__main__":
    main()
