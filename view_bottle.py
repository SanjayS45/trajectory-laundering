"""Watch the Hexfellow unscrew a water-bottle cap, live in 3D.

    external/hexfellow-deploy-106/.venv/bin/mjpython view_bottle.py
    external/hexfellow-deploy-106/.venv/bin/mjpython view_bottle.py --speed 0.5

On macOS the viewer needs ``mjpython`` (bundled with mujoco). Mouse: left-drag
orbits, right-drag pans, scroll zooms. Close the window to quit.

The real pipeline with the viewer attached: the bottle is located from the
head camera (or ground truth, flagged, while perception has no bottle
estimator); every pose is planned on the Hexfellow's own model with
reachability and collision checks; the plan runs through the deploy stack's
IK and MIT servo path: the left hand holds the body, the right hand ratchets
the cap off in wrist strokes and lifts it. The viewer only watches.
"""

import argparse
import time

import trajlaunder  # noqa: F401  (pins numerical threads before numpy loads)
import mujoco
import mujoco.viewer

from trajlaunder import bottle_task as bt
from trajlaunder.hexsim import HexSim, RobotParams, WorldParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed vs real time")
    ap.add_argument("--stroke", type=float, default=None, help="stroke angle, deg")
    a = ap.parse_args()

    bt.align_deploy_paths()
    world = WorldParams()
    cfg = bt.TaskConfig() if a.stroke is None else bt.TaskConfig(stroke_deg=a.stroke)
    with HexSim(world=world, robot=RobotParams()) as sim:
        sim.idle(0.5)
        T_bottle, src, _ = bt.perceive_bottle(sim, world)
        print(f"bottle pose source: {src}")
        with mujoco.viewer.launch_passive(sim.model, sim.data) as v:
            p = T_bottle[:3, 3]
            v.cam.lookat[:] = [p[0], p[1], p[2] + 0.12]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.0, 210, -20
            wall0, sim0 = time.perf_counter(), sim.data.time
            original = sim.tick

            def tick_and_draw(*args, **kw):
                original(*args, **kw)
                if not v.is_running():
                    raise SystemExit
                v.sync()
                lag = (sim.data.time - sim0) / a.speed - (time.perf_counter() - wall0)
                if lag > 0:
                    time.sleep(lag)

            sim.tick = tick_and_draw
            r, plan = bt.run_task(sim, world, cfg, T_bottle)
            sim.tick = original
            print("result:", bt.score(sim, r))
            while v.is_running():
                v.sync()
                time.sleep(0.05)


if __name__ == "__main__":
    main()
