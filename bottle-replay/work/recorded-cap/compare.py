"""Render original decoded right camera beside the integrated replay on the recording clock."""
import os
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parent
root = here.parents[1]
repo = root
sys.path.insert(0, str(repo / "work/umi-demo"))
from replay import build, shift_support_height

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("--views", action="store_true")
parser.add_argument("--azimuth", type=int, default=25)
parser.add_argument("--elevation", type=int, default=-15)
args = parser.parse_args()
out = root / "outputs/Recorded cap alignment"
frames = json.loads((here / "frames.json").read_text())["right"]
cam_t = np.array([(ns - 1795288293070772240) / 1e9 for ns, _ in frames])
run = args.run
fixture = json.loads((run / "run-fixture.json").read_text())
report = json.loads((run / "feasibility.json").read_text())
with (run / "frame-review.csv").open() as f:
    rows = list(csv.DictReader(f))
t = np.array([float(r["recording_time_s"]) for r in rows])
states = np.load(run / "sim-states.npz")
np.testing.assert_allclose(states["time"], [float(r["replay_time_s"]) for r in rows], atol=1e-5, rtol=0)
with tempfile.TemporaryDirectory() as tmp:
    m = build(Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")), fixture, Path(tmp) / "model.xml")
shift_support_height(m, fixture, report["fixture_height_offset_mm"])
data = mujoco.MjData(m)
opt = mujoco.MjvOption()
opt.geomgroup[3:] = 0
camera = mujoco.MjvCamera()
camera.distance = .37
camera.azimuth, camera.elevation = args.azimuth, args.elevation
camera.lookat[:] = [.425, -.022, .825]
latch = m.equality("cap_thread_engaged").id
w, h = 544, 408
from review_font import font
small = font(17)
bold = font(22, True)
label = font(16, True)
teal, amber, white, soft = "#98ead9", "#ffd28c", "#f2f6fa", "#b9ccd7"
nearest = lambda ts, s: int(np.argmin(np.abs(ts-s)))
shell = m.geom("entity_aquafina_cap_shell").id
pads = [m.geom("right_umi_" + side + "_pad").id for side in ("l","r")]
def sim(renderer, j):
    data.qpos[:] = states["qpos"][j]
    data.eq_active[latch] = not states["cap_released"][j]
    mujoco.mj_forward(m,data)
    renderer.update_scene(data,camera=camera,scene_option=opt)
    contacts = data.contact.geom[data.contact.dist<=0]
    cap_pairs = contacts[(contacts == shell).any(axis=1)]
    n = sum((cap_pairs==pad).any() for pad in pads)
    return Image.fromarray(renderer.render()), n

def compose(renderer, seconds, annotation=False):
    i = nearest(cam_t,seconds)
    j = nearest(t,cam_t[i])
    assert abs(t[j]-cam_t[i]) < .021
    r = rows[j]
    y = 62
    frame = Image.new("RGB",(2*w+4,y+h+82),"#15222b")
    with Image.open(here / frames[i][1]) as src:
        frame.paste(src.resize((w,h),Image.Resampling.LANCZOS),(0,y))
    image, n = sim(renderer,j)
    frame.paste(image,(w+4,y))
    d = ImageDraw.Draw(frame)
    for x,title,sub in [(16,"Original recording","Right wrist camera"),(w+20,"HexFellow replay","Same recording  ·  open-loop simulation")]:
        d.text((x,6),title,font=bold,fill=white)
        d.text((x,35),sub,font=small,fill=soft)
    a = cam_t[i]
    source = "Right fingertips twist and regrasp"
    if a >= 18.8: source = "Right hand approaches for the final grasp"
    if a >= 20.45: source = "Cap held between the two blue pads"
    if 24.22 <= a < 24.48: source = "Right hand starts carrying the cap away"
    if 24.48 <= a < 25.32: source = "Cap visibly clear of the bottle neck"
    if a >= 25.32: source = "Right hand opens"
    y2 = y+h+7
    d.text((16,y2),source,font=bold,fill=teal)
    d.text((16,y2+34),f"Recording   {a:.2f} s",font=small,fill=soft)
    deg = np.rad2deg(float(r["cap_yaw_rad"]))
    released = bool(states["cap_released"][j])
    state = "Cap released" if released else "Cap still threaded"
    d.text((w+20,y2),f"{state}   ·   {n} of 2 pads touching",font=bold,fill=amber)
    sub = f"Recording   {t[j]:.2f} s     |     Simulation   {states['time'][j]:.2f} s"
    if not released: sub += f"     |     {deg:.0f}° of 360°"
    d.text((w+20,y2+34),sub,font=small,fill=soft)
    if annotation:
        # Mark the two visible pad-to-skirt contacts on the specific 24.66 s frame.
        for x0,y0,x1,y1 in [(129,180,275,271),(472,177,367,271)]:
            a0,b0 = round(x0*w/640), y+round(y0*h/480)
            a1,b1 = round(x1*w/640), y+round(y1*h/480)
            d.line([(a0,b0),(a1,b1)],fill="#102d35",width=4)
            d.line([(a0,b0),(a1,b1)],fill=teal,width=2)
            d.ellipse((a1-3,b1-3,a1+3,b1+3),fill=teal)
            if x0<200: d.rounded_rectangle((a0-47,b0-22,a0+49,b0),radius=5,fill="#15333c")
            else: d.rounded_rectangle((a0-48,b0-22,a0+48,b0),radius=5,fill="#15333c")
            d.text((a0,b0-10),"Pad contact",anchor="mm",font=label,fill=teal)
    return frame

with mujoco.Renderer(m,height=h,width=w) as renderer:
    if args.views:
        panels=Image.new("RGB",(4*304,3*251),"#111b23")
        d=ImageDraw.Draw(panels)
        for row,(sec,elev) in enumerate([(11,-15),(24.66,-15),(24.66,-42)]):
            for col,az in enumerate([25,100,190,278]):
                camera.azimuth,camera.elevation=az,elev
                im,_=sim(renderer,nearest(t,sec))
                xy=(304*col,251*row)
                panels.paste(im.resize((304,228)),xy)
                d.text((xy[0]+4,xy[1]+229),f"{sec} s   az {az}   el {elev}")
        panels.save(here/"view-choices.jpg")
    else:
        still = compose(renderer,24.656,True)
        still.save(out/"grasp-at-24-66s.jpg", quality=95)
        fps=24
        dst=out/"original-and-retargeted-cap.mp4"
        writer=imageio_ffmpeg.write_frames(str(dst),still.size,fps=fps,codec="libx264",macro_block_size=1,
            output_params=["-crf","19","-movflags","+faststart"],ffmpeg_log_level="error")
        writer.send(None)
        try:
            for s in np.arange(9.0,26.0,1/fps):
                frame=compose(renderer,s)
                writer.send(np.asarray(frame))
                if s<24.656<=s+1/fps:
                    for _ in range(fps*2): writer.send(np.asarray(still))
        finally: writer.close()
        print(dst)
