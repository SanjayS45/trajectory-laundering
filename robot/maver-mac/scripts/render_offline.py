"""Render saved simulated joint states at recording speed. No connection to any hardware."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

W,H = 1280,720
FPS = 24
def font(size, bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', size, index=int(bold))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--still', type=float)
    args=parser.parse_args()
    m=mj.MjModel.from_binary_path(str(args.run/'plant.mjb'))
    d=mj.MjData(m)
    with np.load(args.run/'motion.npz') as data:
        q,t=(data[key] for key in ('qpos','t_rec'))
    m.vis.global_.offwidth=672
    m.vis.global_.offheight=568
    m.vis.quality.offsamples=2
    m.vis.headlight.ambient[:]=.24
    m.vis.headlight.diffuse[:]=.34
    m.vis.headlight.specular[:]=.08
    for i in range(m.nlight):
        m.light_diffuse[i]*=.45
    for i in range(m.ngeom):
        if m.geom_type[i]==mj.mjtGeom.mjGEOM_PLANE or (m.geom_size[i,0]>4 and m.geom_size[i,1]>4):
            m.geom_rgba[i,:3]=[.16,.21,.26]
            m.geom_size[i,:2]=[80,80]
    cams=[]
    for look,dist,az,el in [([.19,0,.97],1.82,212,-29),([.43,-.055,.89],.9,154,-27)]:
        c=mj.MjvCamera();mj.mjv_defaultCamera(c)
        c.lookat[:]=look;c.distance=dist;c.azimuth=az;c.elevation=el
        cams.append(c)
    fg='#f0f5f9';dim='#b3c4d4';accent='#5bdaba';bg='#101923'
    title, label, reg, value=font(29,True),font(17,True),font(18),font(19,True)
    template=Image.new('RGB',(W,H),bg)
    a=ImageDraw.Draw(template)
    a.text((26,17),"HexFellow    /    Bottle replay",font=title,fill=fg)
    a.text((1254,24),"UMI005    /    SESSION 02      •      MUJOCO    /    FREE AIR",font=label,fill=accent,anchor='ra')
    a.text((26,653),"Simulated arms and simplified jaws     /     No bottle contact",fill=dim,font=reg)
    times=np.linspace(t[0],t[-1],round((t[-1]-t[0])*FPS)+1) if args.still is None else [args.still]
    pick=np.clip(np.searchsorted(t,times),0,len(t)-1)
    proc=None
    if args.still is None:
        proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y',
            '-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r',str(FPS),'-i','-','-an','-c:v','libx264',
            '-preset','veryfast','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(args.output)],stdin=subprocess.PIPE)
    try:
        with mj.Renderer(m,568,672) as r:
            for frame,k in enumerate(pick):
                d.qpos[:]=q[k]; mj.mj_forward(m,d)
                img=template.copy()
                for j,c in enumerate(cams):
                    r.update_scene(d,camera=c)
                    x=Image.fromarray(r.render())
                    img.paste(x if j==0 else x.crop((36,0,636,568)),(0 if j==0 else 680,64))
                draw=ImageDraw.Draw(img)
                draw.text((1254,652),f"Recorded time     {t[k]:05.2f}  /  {t[-1]:05.2f} s",fill=fg,font=value,anchor='ra')
                draw.rectangle((26,694,1254,698),fill='#354353')
                draw.rectangle((26,694,26+round(1228*k/(len(t)-1)),698),fill=accent)
                if proc is None: img.save(args.output)
                else: proc.stdin.write(img.tobytes())
                if frame%240==0: print(frame,len(pick),flush=True)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait(): raise RuntimeError("Video encoder failed")

if __name__=='__main__':
    main()
