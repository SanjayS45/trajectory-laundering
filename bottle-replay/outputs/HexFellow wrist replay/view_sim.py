"""Orbit and pause playback of the actual MuJoCo states from the completed simulation."""

import csv
from pathlib import Path
import time
from queue import SimpleQueue

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1] / "work/bottle-replay/wrist-run"
SIDES = ("left", "right")
COLORS = {"left": (0.10, 0.78, 0.71, 1.0), "right": (1.0, 0.49, 0.14, 1.0)}


class Playback:
    def __init__(self, runtime=RUNTIME, output=HERE):
        binary = runtime / "plant.mjb"
        if binary.is_file():
            self.model = mujoco.MjModel.from_binary_path(str(binary))
        else:
            self.model = mujoco.MjModel.from_xml_path(str(runtime / "plant.xml"))
        self.data = mujoco.MjData(self.model)
        with np.load(runtime / "simulated_states.npz") as frames:
            self.times, self.states = frames["time"], frames["qpos"]
        with (output / "tracking.csv").open() as f:
            self.rows = list(csv.DictReader(f))
        if len(self.rows) != len(self.times):
            raise ValueError("Trajectory and physics states do not match")

    def set_time(self, t):
        idx = int(
            np.clip(
                np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 1
            )
        )
        self.data.qpos[:] = self.states[idx]
        self.data.time = self.times[idx]
        mujoco.mj_forward(self.model, self.data)
        return self.rows[idx]


def camera_setup(cam):
    cam.lookat[:] = [0.19, 0, 0.91]
    cam.distance, cam.azimuth, cam.elevation = 1.54, 161, -19


def add_goals(scene, row):
    for side in SIDES:
        item = scene.geoms[scene.ngeom]
        position = np.array([float(row[f"{side}_target_{a}_m"]) for a in "xyz"])
        mujoco.mjv_initGeom(
            item,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.009),
            position,
            np.eye(3).ravel(),
            np.array(COLORS[side], np.float32),
        )
        scene.ngeom += 1


def main():
    import mujoco.viewer

    player = Playback()
    keys = SimpleQueue()
    paused = False
    t = 0.0
    with mujoco.viewer.launch_passive(
        player.model,
        player.data,
        key_callback=keys.put,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        camera_setup(viewer.cam)
        viewer.opt.sitegroup[:] = 0
        last = time.monotonic()
        print("Opened the wrist and bottle replay.", flush=True)
        while viewer.is_running():
            now = time.monotonic()
            if not paused:
                t = (t + now - last) % player.times[-1]
            last = now
            while not keys.empty():
                key = keys.get()
                if key == 32:
                    paused = not paused
                elif key in (81, 256):
                    return
                elif key == 82:
                    t = 0.0
                elif key in (263, 262):
                    t = float(
                        np.clip(t + (-1 if key == 263 else 1), 0, player.times[-1])
                    )
            with viewer.lock():
                row = player.set_time(t)
                viewer.user_scn.ngeom = 0
                add_goals(viewer.user_scn, row)
            viewer.set_texts(
                [
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_100,
                        mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        "UMI005  |  HexFellow replay",
                        f"{t:.1f} / {player.times[-1]:.1f} seconds",
                    ),
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_100,
                        mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                        "Space: pause   Arrows: 1 second   R: restart   Q: quit",
                        "Targets: teal = left, orange = right",
                    ),
                ]
            )
            viewer.sync(state_only=True)
            time.sleep(0.025)


if __name__ == "__main__":
    main()
