"""Show the camera next to two dynamic replays that differ only in tabletop/initial bottle height."""
import os
import csv
import json
import sys
import tempfile
from pathlib import Path
from functools import lru_cache
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont

work=Path(__file__).resolve().parent
root=work.parents[1]
repo=root
sys.path.insert(0,str(repo/'work/umi-demo'))
from replay import build, place_lab_scene
out=root/'outputs/Detachable cap replay'
fixture=json.loads((out/'run-fixture.json').read_text())
origin=1795288293070772240
frames=json.loads((work/'frames.json').read_text())['left']
cam_t=np.array([(t-origin)*1e-9 for t,_ in frames])
w,h=448,336
total=(w*3+6,h+94)
from review_font import font
heading,foot,small=font(22,True),font(20,True),font(15)
bg='#14212D'
fcolors=['#A0E6D4','#FFCB8A','#ADD5FF']
class View:
    def __init__(self,dz,folder,source):
        self.dz=dz
        with tempfile.TemporaryDirectory() as td:
            self.m=build(Path(os.environ.get("HUNTER_DIR", Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")))),fixture,Path(td)/'plant.xml')
        m=self.m
        tag=np.eye(4);tag[:3,3]=fixture['sim_tag_xyz_m'];tag[2,3]+=dz
        if dz: place_lab_scene(m,fixture,tag)
        self.s=np.load(folder/'sim-states.npz')
        self.q=self.s['qpos'];self.released=self.s['cap_released']
        self.ts=source[:len(self.q)]
        self.d=mujoco.MjData(m)
        mujoco.mj_forward(m,self.d)
        self.bot=m.body('entity_aquafina_bottle').id
        self.shell=m.geom('entity_aquafina_silver_body').id
        self.table=m.geom('entity_table_top').id
        mesh=m.geom_dataid[self.shell]
        begin=m.mesh_vertadr[mesh]
        v=m.mesh_vert[begin:begin+m.mesh_vertnum[mesh]]
        d=self.d
        global_pts=d.geom_xpos[self.shell]+v@d.geom_xmat[self.shell].reshape(3,3).T
        local=(global_pts-d.xpos[self.bot])@d.xmat[self.bot].reshape(3,3)
        self.rim=local[local[:,2] < np.min(local[:,2])+.00005]
        assert len(self.rim) >= 12
        self.camera=mujoco.MjvCamera()
        self.camera.lookat[:]=[.44,0,.747];self.camera.distance=.46
        self.camera.azimuth=105;self.camera.elevation=-12
        self.opt=mujoco.MjvOption();self.opt.geomgroup[3:]=0
        self.r=mujoco.Renderer(m,height=h,width=w)
    @lru_cache(maxsize=3)
    def state(self,i):
        m,d=self.m,self.d;d.qpos[:]=self.q[i];d.eq_active[m.equality('cap_thread_engaged').id]=not self.released[i]
        mujoco.mj_forward(m,d)
        normal=d.geom_xmat[self.table].reshape(3,3)[:,2]
        table_top=d.geom_xpos[self.table]+normal*m.geom_size[self.table,2]
        R=d.xmat[self.bot].reshape(3,3)
        rim_mm=(d.xpos[self.bot]+self.rim@R.T-table_top)@normal*1000
        tilt=np.rad2deg(np.arccos(np.clip(R[2,2],-1,1)))
        table_contact=any(set(c.geom)=={self.shell,self.table} and c.dist<=0 for c in d.contact)
        self.r.update_scene(d,camera=self.camera,scene_option=self.opt)
        return Image.fromarray(self.r.render()),float(tilt),rim_mm.max(),rim_mm.min(),table_contact
    def close(self): self.r.close()
with (out/'frame-review.csv').open() as f: rows=list(csv.DictReader(f))
source=np.array([float(row['recording_time_s']) for row in rows])
nominal=View(0,out,source)
lowered=View(-.005,out/'lower-table',source)
raised=View(.005,work/'height-+0.005',source)
with (out/'table-height-check.csv').open('w') as f:
    writer=csv.writer(f, lineterminator='\n')
    writer.writerow(['height_change_mm','source_s','bottle_tilt_deg','lowest_rim_mm_above_table','highest_rim_mm_above_table','instantaneous_bottle_table_contact'])
    for view in [nominal,lowered,raised]:
        for t in [29.5,30.19,30.23,30.27,30.39,30.71,31,32,33]:
            i=np.argmin(abs(view.ts-t));_,angle,high,low,contact=view.state(i)
            writer.writerow([view.dz*1000,round(view.ts[i],3),round(angle,2),round(low,2),round(high,2),contact])
raised.close()
def draw(t):
    i=np.argmin(abs(cam_t-t));t=cam_t[i]
    page=Image.new('RGB',total,bg);pen=ImageDraw.Draw(page)
    with Image.open(work/frames[i][1]) as im: page.paste(im.resize((w,h),Image.Resampling.LANCZOS),(0,40))
    pen.text((12,7),'Original recording',font=heading,fill='white')
    pen.text((12,40+h+3),f'Left-wrist camera    {t:.2f} s',font=foot,fill=fcolors[0])
    pen.text((12,40+h+30),'Half speed   ·   same recording clock in all views',font=small,fill='white')
    for col,(view,label) in enumerate([(nominal,'Simulation  /  nominal table'),(lowered,'Simulation  /  table 5 mm lower')],1):
        x=(w+3)*col
        j=np.argmin(abs(view.ts-t))
        image,angle,high,low,contact=view.state(j)
        page.paste(image,(x,40));pen.text((x+12,7),label,font=heading,fill='white')
        pen.text((x+12,40+h+3),f'{angle:.1f}° from upright',font=foot,fill=fcolors[col])
        pen.text((x+12,40+h+30),f'Recording {view.ts[j]:.3f} s   ·   identical arm and jaw commands',font=small,fill='white')
    return page
try:
    path=out/'same-motion-two-table-heights.mp4'
    movie=imageio_ffmpeg.write_frames(str(path),total,fps=30,codec='libx264',macro_block_size=1,output_params=['-crf','19','-movflags','+faststart'],ffmpeg_log_level='error')
    movie.send(None)
    pauses={int(np.argmin(abs(cam_t-t))):name for t,name in [(30.394,'left-gripper-open.jpg'),(30.694,'at-30-7.jpg')]}
    seen=set()
    try:
        for t in np.arange(28.7,33.02,.5/30):
            i=int(np.argmin(abs(cam_t-t)));frame=draw(t);buf=frame.tobytes();movie.send(buf)
            if i in pauses and i not in seen:
                frame.save(out/pauses[i],quality=95)
                for _ in range(36): movie.send(buf)
                seen.add(i)
        assert seen==set(pauses)
    finally: movie.close()
finally:
    nominal.close();lowered.close()
