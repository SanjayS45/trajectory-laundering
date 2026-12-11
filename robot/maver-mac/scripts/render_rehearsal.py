"""Render two offline lab_rehearsal runs with matched cameras and shared source time."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
import mujoco as mj

W,H=1344,830
FPS=24
INK="#f3f6f9"
SUB="#acc1d1"
CYAN="#76e4ce"
GOLD="#ffbf72"
BG="#0c1723"


def font(n,bold=False):
    try:
        return ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',n,index=int(bold))
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",n)


def load(run):
    info=json.loads((run/"summary.json").read_text())
    with np.load(run/"motion.npz") as data:
        return info, {k:data[k] for k in ["phase","qpos","t_sim","t_rec","tilt","contacts"]}


def video_indices(data):
    def scan(x,start,end,duration):
        return np.clip(np.searchsorted(x,np.linspace(start,end,round(duration*FPS),endpoint=False)),0,len(x)-1)
    tr=data["t_rec"]
    pre=np.flatnonzero(np.isfinite(tr))[0]
    t=tr[pre:]
    # Rehearse the approach, then expand the first contact without changing simulated states.
    return np.r_[scan(data["t_sim"],0,data["t_sim"][pre],4),
                 pre+scan(t,t[0],3.48,1.8),pre+scan(t,3.48,3.87,6),
                 pre+scan(t,3.87,t[-1],(t[-1]-3.87)),len(tr)-1].astype(int)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nominal",type=Path)
    ap.add_argument("cad",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--still",type=int)
    args=ap.parse_args()
    if (Path(__file__).resolve().parents[1]/"runs/current_session.json").exists():
        sys.exit("End any active session first")
    two=[load(args.nominal),load(args.cad)]
    (r0,a),(r1,b)=two
    if (r0["mount"]!="nominal" or r1["mount"]!="cad" or r0["location"]!=r1["location"]
            or r0["fixture"]!=r1["fixture"] or r0["edge_m"]!=r1["edge_m"]
            or not np.array_equal(a["t_rec"],b["t_rec"],equal_nan=True)
            or not np.allclose(a["t_sim"],b["t_sim"])):
        ap.error("Select matched nominal and CAD runs")
    m=mj.MjModel.from_xml_path(str((args.cad/"lab.xml").resolve()))
    d=mj.MjData(m)
    m.vis.global_.offwidth=660
    m.vis.global_.offheight=510
    m.vis.quality.offsamples=2
    m.vis.headlight.ambient[:]=.29
    m.vis.headlight.diffuse[:]=.39
    m.vis.headlight.specular[:]=.09
    m.site_rgba[:,3]=0
    for i in range(m.nlight): m.light_diffuse[i]*=.53
    for i in range(m.ngeom):
        if m.geom_type[i]==mj.mjtGeom.mjGEOM_PLANE or m.geom_size[i,0]>3:
            m.geom_rgba[i,:3]=[.20,.26,.30]
            m.geom_size[i,:2]=[60,60]
    opts=mj.MjvOption()
    opts.geomgroup[3:]=0
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cap=np.array(r1["location"]["cap_m"])
    first=r1["events"].get("bottle / left_umi",{}).get("first",{}).get("step")
    tip=r1["first_tilt_over_15"]
    info=font(20); title=font(32,True); label=font(22,True); badge=font(16,True); note=font(18)
    base=Image.new("RGB",(W,H),BG)
    g=ImageDraw.Draw(base)
    g.text((24,18),"HexFellow    /    Bottle approach",font=title,fill=INK)
    g.text((W-24,30),"UMI005     /     MUJOCO     /     OFFLINE ONLY",font=badge,fill=CYAN,anchor="ra")
    for i,(title_text,color) in enumerate([("Replay’s original pad offset",SUB),("Hunter’s UMI mount geometry",CYAN)]):
        x=10+662*i
        g.rounded_rectangle((x,76,x+660,701),radius=8,fill="#17283a")
        g.text((x+14,90),title_text,font=label,fill=color)
    proc=None
    if args.still is None:
        proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y",
                    "-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-an",
                    "-c:v","libx264","-threads","2","-crf","18","-preset","veryfast",
                    "-pix_fmt","yuv420p","-movflags","+faststart",str(args.out)],stdin=subprocess.PIPE)
    indices=video_indices(a) if proc else [args.still]
    try:
        with mj.Renderer(m,height=510,width=660) as renderer:
            for count,k in enumerate(indices):
                image=base.copy()
                draw=ImageDraw.Draw(image)
                t=a["t_rec"][k]
                approach=not np.isfinite(t)
                slow=3.48<=t<3.87
                if approach:
                    cam.lookat[:]=[.23,0,.85];cam.distance=1.73;cam.azimuth=153;cam.elevation=-22
                elif t<3.91:
                    cam.lookat[:]=cap+[0,.025,-.075];cam.distance=.58;cam.azimuth=201;cam.elevation=-32
                else:
                    cam.lookat[:]=cap+[-.035,0,-.055];cam.distance=.89;cam.azimuth=196;cam.elevation=-24
                for i,(r,s) in enumerate(two):
                    x=10+i*662
                    d.qpos[:]=s["qpos"][k]
                    mj.mj_forward(m,d)
                    renderer.update_scene(d,camera=cam,scene_option=opts)
                    image.paste(Image.fromarray(renderer.render()),(x,132))
                    tilt=s["tilt"][k]
                    draw.text((x+14,662),f"Bottle tilt   {tilt:.1f}°",font=info,fill=GOLD if tilt>15 else INK)
                    if r["cap_released"] is None or k<r["cap_released"]["step"]:
                        draw.text((x+642,662),"Cap attached",font=info,fill=SUB,anchor="ra")
                clock=f"Approach   /   {a['phase'][k]}" if approach else f"Recording   {t:.3f} s"
                draw.text((24,725),clock,font=label,fill=INK)
                if approach:
                    misses=sum(r["approach_misses"] for r in r1["ik"].values())
                    msg=(f"CAD approach misses {misses} targets. Simulation continues for diagnosis."
                         if misses else "Starting from the saved arm angles and 300 mm lift")
                elif tip is not None and k>=tip["step"]:
                    msg="The bottle tips out of reach." if t>4.0 else "The bottle tips before the right hand reaches the cap."
                elif first is not None and k>=first:
                    msg="The side of the left gripper catches the bottle."
                else:
                    msg="Watch the left fingers approach the bottle."
                draw.text((W-24,725),msg,font=label,fill=GOLD if slow else INK,anchor="ra")
                caption="Slow motion" if slow else ("Setup" if approach else "Recorded pace" if t>=3.87 else "Slowed approach")
                draw.text((24,768),caption+"    /    Same filtered motion and bottle location in both views",font=note,fill=SUB)
                draw.text((W-24,768),"Table 670 mm    /    Cap target 855 mm",font=note,fill=SUB,anchor="ra")
                draw.rectangle((24,806,W-24,809),fill="#344658")
                draw.rectangle((24,806,24+(W-48)*count/max(1,len(indices)-1),809),fill=CYAN)
                if proc: proc.stdin.write(image.tobytes())
                else: image.save(args.out)
                if count%160==0: print(count,len(indices),flush=True)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait(): raise RuntimeError("Video encoder failed")


if __name__=="__main__": main()
