"""Render two saved physics states from a fixed viewpoint beside the same wrist image."""
import os
from pathlib import Path
import json
import tempfile
import csv
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import mujoco
from scene import root, run, camera_cache, recorded, pts, seconds, state
from replay import build, contact_categories, shift_support_height
from views import cam, opt, pixel

destination = root/'outputs/Table height sensitivity'
original_idx=int(np.argmin(abs(pts-25.59)))
timestamp=pts[original_idx]
j=int(np.argmin(abs(seconds-timestamp)))
w,h=400,300
img=Image.new('RGB',(3*w+8,h+102),'#172631')
draw=ImageDraw.Draw(img)
from review_font import font
def heading(x,a,b):
    draw.text((x+10,6),a,font=font(21,True),fill='#f2f7f9')
    draw.text((x+10,34),b,font=font(16),fill='#bdd0dc')
heading(0,'Original recording',f'Right wrist camera   ·   {timestamp:.2f} s')
with Image.open(camera_cache/recorded[original_idx][1]) as im:
    img.paste(im.resize((w,h),Image.Resampling.LANCZOS),(0,60))
draw.text((10,371),'Cap at the tabletop',font=font(18,True),fill='#a6f0df')
for col,(folder,title) in enumerate([(run,'Table in the replay'),(destination/'offset-minus-35','Table lowered 30 mm')],1):
    f=json.loads((folder/'run-fixture.json').read_text())
    report=json.loads((folder/'feasibility.json').read_text())
    with tempfile.TemporaryDirectory() as temp:
        m=build(Path(os.environ.get("HUNTER_DIR", Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")))),f,Path(temp)/'scene.xml')
    shift_support_height(m,f,report['fixture_height_offset_mm'])
    s=np.load(folder/'sim-states.npz')
    d=mujoco.MjData(m);d.qpos[:]=s['qpos'][j]
    d.eq_active[m.equality('cap_thread_engaged').id]=not s['cap_released'][j]
    mujoco.mj_forward(m,d)
    cats=contact_categories(m)
    contacts=[c for c in d.contact if c.dist<=0 and {cats[v] for v in c.geom}=={'right tool','table'}]
    camera=cam(148,-10,.34,(.475,-.181,.700))
    with mujoco.Renderer(m,height=h,width=w) as r:
        r.update_scene(d,camera=camera,scene_option=opt)
        im=Image.fromarray(r.render())
        if contacts:
            c=next((c for c in contacts if 'right_umi_r_pad' in [m.geom(int(v)).name for v in c.geom]),contacts[0])
            x,y=pixel(r,c.pos,w,h)
            ImageDraw.Draw(im).ellipse((x-9,y-9,x+9,y+9),outline='#fd5649',width=3)
    off=col*(w+4)
    heading(off,title,'Same motor commands and camera viewpoint')
    img.paste(im,(off,60))
    draw.text((off+10,371),'Right finger touches table' if contacts else 'Right tool clear at this frame',font=font(18,True),fill='#ffd792' if contacts else '#a6f0df')
img.save(destination/'table-height-at-25-59s.jpg',quality=95)
