"""Render the decoded left-wrist camera and the saved open-loop states on the source clock."""
import os
import csv
import json
import math
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

work = Path(__file__).resolve().parent
root = work.parents[1]
repo = root
sys.path.insert(0, str(repo / "work/umi-demo"))
from model import build

run = repo / "outputs/UMI mounted demo"
output = root / "outputs/Set-down comparison"
output.mkdir(parents=True, exist_ok=True)
origin = 1795288293070772240
source = json.loads((work / "frames.json").read_text())["left"]
camera_times = np.array([(ns - origin) / 1e9 for ns, name in source])
with (run / "frame-review.csv").open() as f:
    rows = list(csv.DictReader(f))
source_times = np.array([float(row["recording_time_s"]) for row in rows])
replay_times = np.array([float(row["replay_time_s"]) for row in rows])
states = np.load(run / "sim-states.npz")
assert np.allclose(states["time"], replay_times, atol=0.00001, rtol=0)
assert json.loads((run / "registration.json").read_text())["scene_placement"] == "simulated_fixture"

width, height, header, footer = 576, 432, 64, 70
canvas_size = (2 * width + 4, header + height + footer)
bg = (20, 29, 37)
white = (245, 248, 248)
soft = (184, 200, 210)
mint = (106, 241, 192)
orange = (255, 193, 110)
from review_font import font
title_font, info_font, small_font = font(24, True), font(21, True), font(16)

# Each pair is the hand-marked neck-ring center and bottom-rim center in an 800x600 preview.
stops = [
    (30.394, ((410, 42), (388, 513)), "Left jaws visibly clear", "bottle-at-release.jpg"),
    (30.694, ((430, 58), (393, 503)), "After release", "bottle-at-30-7.jpg"),
]
marked = {int(np.argmin(abs(camera_times - t))): (points, name, file)
          for t, points, name, file in stops}
fixture = json.loads((run / "fixture.json").read_text())
with tempfile.TemporaryDirectory() as tmp:
    model = build(Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")), fixture, Path(tmp) / "plant.xml")
data = mujoco.MjData(model)
camera = mujoco.MjvCamera()
camera.lookat[:] = [.44, 0, .747]
camera.distance, camera.azimuth, camera.elevation = .46, 105, -12
opt = mujoco.MjvOption()
opt.geomgroup[3:] = 0
body = model.body("entity_aquafina_bottle").id

def draw_axis(draw, points):
    top, base = [(round(x * width / 800), round(y * height / 600) + header) for x,y in points]
    for y in range(top[1], base[1], 13):
        dash = ((base[0], y), (base[0], min(y + 7, base[1])))
        draw.line(dash, fill=(42, 49, 54), width=4)
        draw.line(dash, fill=white, width=2)
    draw.line([base, top], fill=(15, 60, 53), width=5)
    draw.line([base, top], fill=mint, width=3)
    for x,y in [top, base]:
        draw.ellipse((x-4,y-4,x+4,y+4), fill=mint, outline=(15,60,53))

@lru_cache(maxsize=4)
def original(i):
    with Image.open(work / source[i][1]) as image:
        return image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)

fps = 30
cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt",
       "rgb24", "-s", f"{canvas_size[0]}x{canvas_size[1]}", "-r", str(fps), "-i", "-", "-an",
       "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
       "-movflags", "+faststart", str(output / "bottle-release-side-by-side.mp4")]
with mujoco.Renderer(model, height=height, width=width) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
    @lru_cache(maxsize=2)
    def sim_frame(j):
        data.qpos[:] = states["qpos"][j]
        mujoco.mj_forward(model, data)
        axis = data.xmat[body].reshape(3,3)[:,2]
        angle = math.degrees(math.acos(np.clip(axis[2], -1, 1)))
        reported = float(rows[j]["bottle_tilt_deg"])
        assert abs(angle - reported) < 0.01, (j, angle, reported)
        renderer.update_scene(data, camera=camera, scene_option=opt)
        return Image.fromarray(renderer.render()), angle

    def compose(i, annotation=None):
        t = camera_times[i]
        j = int(np.argmin(abs(source_times - t)))
        simulated, angle = sim_frame(j)
        page = Image.new("RGB", canvas_size, bg)
        page.paste(original(i), (0,header))
        page.paste(simulated, (width+4,header))
        pen = ImageDraw.Draw(page)
        for x,title,sub in [(16,"Original recording","Left-wrist camera"),(width+20,"HexFellow simulation","Open-loop replay with the mounted UMI grippers")]:
            pen.text((x,5),title,font=title_font,fill=white)
            pen.text((x,36),sub,font=small_font,fill=soft)
        base_y = header + height + 7
        if annotation:
            points, label, _ = annotation
            draw_axis(pen,points)
            (tx,ty),(bx,by)=points
            angle2d=math.degrees(math.atan2(abs(tx-bx),by-ty))
            line1=f"{label}   ·   ~{angle2d:.0f}° from image vertical"
            line2=f"Camera {t:.3f} s   ·   Solid line: bottle   /   dashed: image vertical"
        else:
            line1=f"Recording time   {t:.2f} s"
            line2="Half speed"
        pen.text((16,base_y),line1,font=info_font,fill=mint)
        pen.text((16,base_y+32),line2,font=small_font,fill=soft)
        pen.text((width+20,base_y),f"Bottle tilt   {angle:.1f}° from gravity",font=info_font,fill=orange)
        pen.text((width+20,base_y+32),f"Recording {source_times[j]:.3f} s   ·   Replay {replay_times[j]:.3f} s",font=small_font,fill=soft)
        return page

    shown = set()
    for target in np.arange(28.70,33.021,0.5/fps):
        i = int(np.argmin(abs(camera_times-target)))
        annotation=marked.get(i)
        frame=compose(i,annotation)
        if annotation and i not in shown:
            frame.save(output/annotation[2],quality=96)
            encoder.stdin.write(frame.tobytes()*1)
            for _ in range(42):
                encoder.stdin.write(frame.tobytes())
            shown.add(i)
        else:
            encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    assert encoder.wait()==0
    assert shown == set(marked)
print(output)
