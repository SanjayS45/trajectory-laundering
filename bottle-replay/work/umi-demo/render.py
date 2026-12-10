"""Render the integrated, contact-simulated states recorded by replay.py."""

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np

from model import build
from replay import DEMO, place_lab_scene, rigid, shift_support_height


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hunter-dir", type=Path, required=True)
    p.add_argument("--fixture", type=Path, help="Override the saved run fixture")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--fps", type=int, default=15)
    a = p.parse_args()
    fixture_path = a.fixture or a.run / "run-fixture.json"
    if a.fixture is None and not fixture_path.exists():
        fixture_path = DEMO / "fixture.json"
    fixture = json.loads(fixture_path.read_text())
    reg = json.loads((a.run / "registration.json").read_text())
    if reg.get("clearance_rehearsal"):
        fixture["bottle_placement_adjustment_m"] = [0.30, -0.18, 0.0]
    with tempfile.TemporaryDirectory() as tmp:
        m = build(a.hunter_dir, fixture, Path(tmp) / "plant.xml")
    if reg.get("scene_placement") == "external_registration":
        place_lab_scene(m, fixture, rigid(reg["T_base_tag"]))
    shift_support_height(m, fixture, reg.get("fixture_height_offset_mm", 0.0))
    d = mujoco.MjData(m)
    wide = mujoco.MjvCamera()
    wide.lookat[:] = [0.25, 0, 0.87]
    wide.distance = 1.72
    wide.azimuth = 147
    wide.elevation = -13
    close = mujoco.MjvCamera()
    bottle = m.qpos0[int(m.jnt_qposadr[m.joint("entity_aquafina_bottle_pose").id]) :][
        :3
    ]
    close.lookat[:] = bottle + [0, 0, 0.10]
    if reg.get("clearance_rehearsal"):
        close.lookat[:] = np.median(
            np.load(a.run / "sim-states.npz")["moving_pad_center_m"].reshape(-1, 3),
            axis=0,
        )
    close.distance = 0.61
    close.azimuth = 210
    close.elevation = -17
    # Hunter marks its convex collision hulls as group 3 (hidden in a normal render).
    opt = mujoco.MjvOption()
    opt.geomgroup[3:] = 0
    src = np.load(a.run / "sim-states.npz")
    ts = src["time"]
    poses = src["qpos"]
    release_latch = (
        m.equality("cap_thread_engaged").id if "cap_thread" in fixture else None
    )
    released = src["cap_released"] if release_latch is not None else None
    with (a.run / "frame-review.csv").open() as f:
        rows = list(csv.DictReader(f))
    w, h = 480, 360
    output = a.run / "open-loop.mp4"
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{2 * w}x{h + 52}",
        "-r",
        str(a.fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with (
        mujoco.Renderer(m, height=h, width=w) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):
        for t in np.linspace(ts[0], ts[-1], round((ts[-1] - ts[0]) * a.fps) + 1):
            i = min(np.searchsorted(ts, t), len(ts) - 1)
            if i and abs(ts[i - 1] - t) < abs(ts[i] - t):
                i -= 1
            d.qpos[:] = poses[i]
            if release_latch is not None:
                d.eq_active[release_latch] = not released[i]
            mujoco.mj_forward(m, d)
            frame = np.empty((h + 52, 2 * w, 3), dtype=np.uint8)
            frame[h:] = [19, 25, 30]
            for j, cam in enumerate([wide, close]):
                renderer.update_scene(d, camera=cam, scene_option=opt)
                frame[:h, j * w : (j + 1) * w] = renderer.render()
            cv2.putText(
                frame,
                "HexFellow  /  two actuated UMI grippers",
                (15, h + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.57,
                (233, 239, 243),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"{fixture['recording']}   |   Open-loop simulation",
                (15, h + 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.47,
                (166, 208, 213),
                1,
                cv2.LINE_AA,
            )
            src_s = float(rows[i]["recording_time_s"])
            tilt = float(rows[i]["bottle_tilt_deg"])
            cv2.putText(
                frame,
                f"Recording {src_s:4.1f} s   |   Replay {t:4.1f} s",
                (w + 12, h + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (233, 239, 243),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Bottle tilt {tilt:.0f} deg"
                + (
                    ("  |  Cap released" if released[i] else "  |  Cap on thread")
                    if release_latch is not None
                    else ""
                ),
                (w + 12, h + 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (246, 174, 102) if tilt > 45 else (166, 208, 213),
                1,
                cv2.LINE_AA,
            )
            if abs(t - 12) < 0.5 / a.fps:
                cv2.imwrite(
                    str(a.run / "preview.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                )
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoder failed")
    print(output)


if __name__ == "__main__":
    main()
