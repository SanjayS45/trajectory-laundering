"""Synchronize original wrist footage and microphone audio to recorded MuJoCo states."""

import argparse
from bisect import bisect_right
import json
import subprocess
import wave
import tempfile
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from view_sim import HERE, SIDES, Playback, camera_setup, add_goals

PROJECT = HERE.parents[1]
WIDTH, HEIGHT = 1184, 644
FPS = 20
INK = "#182d3b"
MUTED = "#476071"
BG = "#f6f7f5"
TEAL = "#007d73"
ORANGE = "#ad501d"
FONTDIR = Path("/System/Library/Fonts/Supplemental")


def font(size, bold=False):
    file = FONTDIR / ("Arial Bold.ttf" if bold else "Arial.ttf")
    return ImageFont.truetype(str(file if file.exists() else "DejaVuSans.ttf"), size)


TITLE = font(28, True)
LABEL = font(16, True)
SMALL = font(15)
TIME = font(19, True)


def original(session, audit, duration, wavpath):
    origin = audit["time_origin_ns"]
    cams = {s: [] for s in SIDES}
    rate = 48_000
    pcm = np.zeros(round(duration * rate), np.int16)
    for name in audit["source_files"]:
        directory = session / name.split("_")[-2]
        meta = json.loads((directory / "meta.json").read_text())
        for s in SIDES:
            cams[s].extend(
                ((stamp - origin) / 1e9, directory / file)
                for stamp, file in meta["cams"][s]
            )
        with wave.open(str(directory / "audio.wav")) as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (rate, 1, 2):
                raise ValueError("Unexpected mic format")
            samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
        offset = round((meta["audio_start"] - origin) / 1e9 * rate)
        a, b = max(0, offset), min(len(pcm), offset + len(samples))
        if a < b:
            pcm[a:b] = samples[a - offset : b - offset]
    peak = np.max(np.abs(pcm.astype(float)))
    gain = min(10 ** (18 / 20), 31000 / max(1.0, peak))
    with wave.open(str(wavpath), "wb") as dest:
        dest.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        dest.writeframes(np.round(pcm * gain).astype("<i2").tobytes())
    return {s: tuple(zip(*sorted(items))) for s, items in cams.items()}


def status(row):
    if row["left_position_status"] == "estimated_opening_from_video":
        return "Opening reach estimated from the camera and tracking reacquisition."
    if row["left_position_status"] == "simulated_hold_unobserved":
        return "Opening reach: left target held at the first reliable position."
    if row["left_position_status"] in ("estimated_review", "boundary_anchor"):
        return "Left target uses the estimated path across the tracking gap."
    if row["ik_status"].startswith("RECOVERING"):
        return "IK recovery: the requested motion exceeded a solver constraint."
    if row["left_position_status"].startswith("review"):
        return "Left tracking sample flagged for review."
    return "Recorded wrist rotations. Bottle placement and fingertip offsets are estimated."


def mark_target(draw, scene, position, color):
    # Project through MuJoCo's rendered stereo-average camera; draw the ring even when jaws occlude the dot.
    camera = scene.camera[0]
    eye = (camera.pos + scene.camera[1].pos) / 2
    delta = position - eye
    z = delta @ camera.forward
    if z <= 0:
        return
    focal = 444 * camera.frustum_near / (camera.frustum_top - camera.frustum_bottom)
    x = 348 + 818 / 2 + focal * (delta @ np.cross(camera.forward, camera.up)) / z
    y = 76 + 444 / 2 - focal * (delta @ camera.up) / z
    draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline="white", width=4)
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=color, width=3)


def render(still_only=False):
    player = Playback()
    audit = json.loads((HERE.parent / "Bottle motion audit/audit.json").read_text())
    dur = player.times[-1]
    model = player.model
    model.vis.global_.offwidth, model.vis.global_.offheight = 818, 444
    model.vis.quality.shadowsize = 1024
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    cam = mujoco.MjvCamera()
    camera_setup(cam)
    closeup = mujoco.MjvCamera()
    closeup.azimuth, closeup.elevation, closeup.distance = 151, -26, 0.46
    scale = json.loads((HERE / "run.json").read_text())[
        "simulation_seconds_per_source_second"
    ]
    with (
        tempfile.TemporaryDirectory() as tmp,
        mujoco.Renderer(model, height=444, width=818) as renderer,
    ):
        wav = Path(tmp) / "mic.wav"
        cameras = original(PROJECT / "work/umi-clip", audit, dur, wav)
        cache = {}

        def frame(t):
            row = player.set_time(t)
            renderer.update_scene(player.data, camera=cam, scene_option=opt)
            add_goals(renderer.scene, row)
            image = Image.new("RGB", (WIDTH, HEIGHT), BG)
            image.paste(Image.fromarray(renderer.render()), (348, 76))
            draw = ImageDraw.Draw(image)
            draw.text((18, 13), "Bottle demonstration", font=TITLE, fill=INK)
            draw.text((348, 14), "HexFellow wrist replay", font=TITLE, fill=INK)
            draw.text((1040, 23), f"{t:05.2f} / {dur:.2f} s", font=SMALL, fill=MUTED)
            draw.text((19, 50), "Original UMI wrist cameras", font=SMALL, fill=MUTED)
            draw.text(
                (349, 50),
                f"Rings show targets  ·  {scale:g} simulated seconds per second of footage",
                font=SMALL,
                fill=MUTED,
            )
            for i, s in enumerate(SIDES):
                stamps, paths = cameras[s]
                j = max(0, bisect_right(stamps, t) - 1)
                if s not in cache or cache[s][0] != j:
                    with Image.open(paths[j]) as camera_image:
                        cache[s] = (
                            j,
                            camera_image.convert("RGB").resize(
                                (308, 231), Image.Resampling.LANCZOS
                            ),
                        )
                y = 76 + 244 * i
                image.paste(cache[s][1], (19, y))
                col = TEAL if s == "left" else ORANGE
                target = np.array(
                    [float(row[f"{s}_target_{axis}_m"]) for axis in "xyz"]
                )
                mark_target(draw, renderer.scene, target, col)
                draw.rounded_rectangle((27, y + 8, 131, y + 33), radius=4, fill=col)
                draw.text(
                    (32, y + 12), s.title() + " gripper", font=LABEL, fill="white"
                )
                x = 350 + i * 405
                jaw = "open" if row[s + "_command_open"] == "1" else "close"
                err = float(row[s + "_error_mm"])
                draw.text(
                    (x, 533), f"{s.title()} gripper  ·  {jaw}", font=LABEL, fill=col
                )
                draw.text(
                    (x, 559),
                    f"Error {err:.1f} mm  /  {float(row[s + '_angular_error_deg']):.1f}°",
                    font=SMALL,
                    fill=INK,
                )
            cap = player.data.body("entity_aquafina_cap").xpos
            base = player.data.body("entity_aquafina_bottle").xpos
            closeup.lookat[:] = 0.65 * cap + 0.35 * base
            renderer.update_scene(player.data, camera=closeup, scene_option=opt)
            zoom = Image.fromarray(renderer.render()).resize(
                (239, 130), Image.Resampling.LANCZOS
            )
            draw.rectangle((920, 379, 1163, 513), fill="white")
            image.paste(zoom, (922, 381))
            draw.rectangle((922, 381, 977, 400), fill=INK)
            draw.text((925, 382), "Bottle", font=SMALL, fill="white")
            draw.line((18, 593, 1166, 593), fill="#ccd2d2", width=1)
            draw.text((19, 606), status(row), font=SMALL, fill=MUTED)
            return image

        frame(6.8).save(HERE / "replay-preview.jpg", quality=90)
        if still_only:
            return
        output = Path(tmp) / "render.mp4"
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
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(wav),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "3",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(output),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i in range(int(np.ceil(dur * FPS))):
                encoder.stdin.write(frame(i / FPS).tobytes())
                if i and i % 250 == 0:
                    print(f"Rendered {i} frames", flush=True)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Video encoder failed")
        import shutil

        shutil.move(output, HERE / "Bottle replay.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--still-only", action="store_true")
    render(parser.parse_args().still_only)
