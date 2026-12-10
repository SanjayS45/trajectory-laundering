"""Compare the original left wrist image with the physical pad contacts in the saved replay."""
import json
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
from scene import (root, here, camera_cache, seconds, state, data, model, cats)
from views import cam, opt, pixel

src=json.loads((camera_cache/'frames.json').read_text())['left']
ns,filename=min(src,key=lambda f:abs((f[0]-1795288293070772240)/1e9-10.04))
tm=(ns-1795288293070772240)/1e9
i=int(np.argmin(abs(seconds-tm)))
state(i)
b=data.body('entity_aquafina_bottle')
axis=b.xmat.reshape(3,3)[:,2]; pts=[]
for c in data.contact:
    ids=[int(x) for x in c.geom];names=[model.geom(x).name for x in ids]
    if c.dist<=0 and {cats[x] for x in ids}=={'bottle','left tool'} and any(n.endswith('_pad') for n in names):
        pts.append((c.pos.copy(),float((c.pos-b.xpos)@axis)*1000))
assert len(pts)>=2
w,h=480,360;header=52
page=Image.new('RGB',(2*w+4,header+h+70),'#182630')
draw=ImageDraw.Draw(page)
from review_font import font
with Image.open(camera_cache/filename) as im:
    page.paste(im.resize((w,h),Image.Resampling.LANCZOS),(0,header))
camera=cam(195,-10,.32,b.xpos+axis*.095)
with mujoco.Renderer(model,height=h,width=w) as renderer:
    renderer.update_scene(data,camera=camera,scene_option=opt)
    im=Image.fromarray(renderer.render())
    pen=ImageDraw.Draw(im)
    for pos,height in pts:
        x,y=pixel(renderer,pos,w,h)
        pen.ellipse((x-6,y-6,x+6,y+6),outline='#452f00',width=3)
        pen.ellipse((x-5,y-5,x+5,y+5),outline='#ffcc65',width=2)
    page.paste(im,(w+4,header))
for col,(title,sub,body,caption) in enumerate([
    ('Original left wrist camera',f'Recording {tm:.2f} s','Blue pads flank the lower part of the label','The wrist camera looks down onto the grip.'),
    ('Simulated bottle and left gripper',f'Matched recording {seconds[i]:.2f} s','Pad contacts 107 and 122 mm above the base','Circles mark MuJoCo contact points in the 3D model.')]):
    x=col*(w+4)+12
    draw.text((x,4),title,font=font(20,True),fill='#f0f6fa')
    draw.text((x,30),sub,font=font(14),fill='#bed1df')
    draw.text((x,header+h+8),body,font=font(17,True),fill=['#acebdb','#ffda95'][col])
    draw.text((x,header+h+39),caption,font=font(15),fill='#cbd7df')
dest=root/'outputs/Table height sensitivity/left-grasp-on-aquafina.jpg'
page.save(dest,quality=95)
print(dest,[(round(height,2)) for pos,height in pts])
