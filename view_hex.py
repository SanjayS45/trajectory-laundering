"""Watch the Hexfellow extract and stack a Jenga block, live in 3D.

    external/hexfellow-deploy-106/.venv/bin/mjpython view_hex.py
    external/hexfellow-deploy-106/.venv/bin/mjpython view_hex.py --speed 0.5

On macOS the viewer needs ``mjpython`` (bundled with mujoco). Mouse: left-drag
orbits, right-drag pans, scroll zooms. Close the window to quit.

This is the real pipeline, start to finish, with the viewer attached:
  1. the head camera image is rendered and the tower is located from the
     ArUco marker (perception) -- the controller never sees simulator state;
  2. a jenga-v2 demonstration is cleaned and retargeted onto the target block;
     every pose is checked for reachability and collisions on the Hexfellow's
     own model; the tower height is measured from the head-camera depth;
  3. the plan runs through the Hexfellow deploy stack's IK and MIT servo
     path: the left arm probes the block (backing out if the layers above
     move), pushes it out with the poker; the right arm pulls, lifts, stacks.
The viewer only watches. Physics is identical with or without it.
"""

import argparse
import time

import trajlaunder  # noqa: F401  (pins numerical threads before numpy loads)
import mujoco
import mujoco.viewer
import numpy as np

from trajlaunder import jenga_task as jt
from trajlaunder import perception as pc
from trajlaunder import so100
from trajlaunder.hexsim import HexSim, WorldParams, RobotParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=8, help="even layer to extract from")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed vs real time")
    a = ap.parse_args()

    world = WorldParams()
    cfg = jt.TaskConfig(layer=a.layer)
    with HexSim(world=world, robot=RobotParams()) as sim:
        sim.idle(1.0)                                  # tower seats on its thickness scatter
        # Perception: the same call that runs on a real head-camera frame.
        T_cam = pc.camera_pose_in_base(sim.measured()["joint_positions"])
        T_tower, info = pc.estimate_tower_pose(
            sim.render_head(), sim.plant.scene.camera_k, T_cam,
            marker_offset=world.marker_offset, marker_size=world.marker_size,
            marker_id=world.marker_id, table_z=world.table_top_z)
        if T_tower is None:
            raise SystemExit("marker not detected")
        print(f"tower located at {np.round(T_tower[:3, 3], 4)} "
              f"(reprojection {info['reproj_err_px']:.2f} px)")
        demo = jt.choose_demo(so100.load_jenga_v2(), cfg.push_depth)
        print(f"retargeting jenga-v2 episode {demo.meta['episode_index']}")

        with mujoco.viewer.launch_passive(sim.model, sim.data) as v:
            v.cam.lookat[:] = [world.tower_xy[0], 0.0, world.table_top_z + 0.1]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.3, 210, -20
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
            p0 = sim.block_positions()
            # Probe-and-select: measure the tower height, probe the centre
            # block, back out and try slot 0 if it is tight, then extract and stack.
            res, used, tries = jt.run_task(sim, world, cfg, T_tower, demo=demo, slots=(1, 0))
            sim.tick = original
            # Score against the TRUE tower pose (evaluator only), never the
            # estimate -- otherwise a perception error could hide a failure.
            T_true = np.eye(4)
            T_true[:3, 3] = [*world.tower_xy, world.table_top_z]
            print("result:", jt.score(sim, used, p0, T_true), res.abort_reason, "tries:", tries)
            while v.is_running():
                v.sync()
                time.sleep(0.05)


if __name__ == "__main__":
    main()
