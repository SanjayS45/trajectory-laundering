"""Watch the simulation live in MuJoCo's interactive 3D viewer.

    .venv/bin/mjpython view_sim.py                      # guided tour, loops
    .venv/bin/mjpython view_sim.py --episode tremor_0   # one benchmark episode
    .venv/bin/mjpython view_sim.py --speed 0.5          # slow motion

On macOS the viewer must run under ``mjpython`` (installed with mujoco), not
plain ``python``. Mouse: left-drag to orbit, right-drag to pan, scroll to zoom.
Close the window to quit.

Each episode is a real benchmark demonstration, played twice on a freshly
reset tower: first RAW (recorded poses straight through IK), then through the
FULL pipeline. The red block is the target. Outcomes are printed to the
terminal as they happen and match results/ablation_report.txt exactly -- the
viewer only watches; it does not change the physics.
"""

import argparse
import time

import mujoco
import mujoco.viewer

from trajlaunder import ablation, pipeline
from trajlaunder.robot import Robot
from trajlaunder.simulate import JengaSim
from trajlaunder.tower import Tower

TOUR = ["slam_jump_0", "tremor_0", "out_of_reach_0", "clean_0"]


def verdict(res):
    if res.collapsed:
        return "TOWER COLLAPSED"
    if res.success:
        return f"extracted {res.target_disp * 1e3:.0f} mm, tower intact"
    return "no extraction, tower intact"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", action="append",
                    help="benchmark episode id, e.g. slam_jump_0 (repeatable)")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--once", action="store_true", help="do not loop")
    a = ap.parse_args()

    tower = Tower()
    robot = Robot(obstacles=tower.obstacles())
    sim = JengaSim(robot, tower)
    eps = {e.episode_id: e for e in ablation.make_benchmark(k=6)}
    names = a.episode or TOUR

    # Precompute both trajectories per episode so playback never stalls.
    plans = []
    for name in names:
        ep = eps[name]
        target = tuple(ep.meta["block"])
        q_raw, t_raw = pipeline.naive_ik(ep, robot)
        out = pipeline.process(ep, robot, T_task_now=tower.frame())
        full = None
        if out.bucket != pipeline.REJECT and len(out.cleaned) == 1:
            rt = next(r for r in out.retargets if r.ok)
            full = (rt.q, rt.times)
        plans.append((name, target, (q_raw, t_raw), full, out))
        print(f"prepared {name}: target block {target}, "
              f"pipeline verdict {out.bucket}")

    with mujoco.viewer.launch_passive(sim.model, sim.data) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        v.cam.fixedcamid = mujoco.mj_name2id(
            sim.model, mujoco.mjtObj.mjOBJ_CAMERA, "closeup")
        while v.is_running():
            for name, target, raw, full, out in plans:
                print(f"\n=== {name}  (target {target}) ===")
                print("  RAW replay ...", flush=True)
                res = sim.run(*raw, target, viewer=v, speed=a.speed)
                if not v.is_running():
                    return
                print(f"  RAW:  {verdict(res)}")
                time.sleep(1.5)
                if full is None:
                    print(f"  FULL: not executed -- pipeline said {out.bucket} "
                          f"({'; '.join(out.reasons) or 'split into fragments'})")
                    continue
                print("  FULL pipeline ...", flush=True)
                res = sim.run(*full, target, viewer=v, speed=a.speed)
                if not v.is_running():
                    return
                print(f"  FULL: {verdict(res)}")
                time.sleep(1.5)
            if a.once:
                break


if __name__ == "__main__":
    main()
