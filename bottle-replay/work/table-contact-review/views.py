from scene import *
from PIL import Image, ImageDraw
opt=mujoco.MjvOption()
opt.geomgroup[3:]=0
opt.sitegroup[:]=0
def cam(az,el,dist=.47,at=(.468,-.149,.718)):
    c=mujoco.MjvCamera()
    c.lookat[:]=at;c.azimuth=az;c.elevation=el;c.distance=dist
    return c
def pixel(renderer, pos, w,h):
    eyes=renderer.scene.camera
    centers=np.mean([e.pos for e in eyes],axis=0)
    forward=np.mean([e.forward for e in eyes],axis=0);forward/=np.linalg.norm(forward)
    up=np.mean([e.up for e in eyes],axis=0);up/=np.linalg.norm(up)
    right=np.cross(forward,up)
    vec=pos-centers
    e=eyes[0]
    scale=h*e.frustum_near/(e.frustum_top-e.frustum_bottom)
    return (round(w/2+scale*(vec@right)/(vec@forward)),round(h/2-scale*(vec@up)/(vec@forward)))
if __name__=='__main__':
    from PIL import Image
    w,h=288,216;sheet=Image.new('RGB',(w*5,(h+28)*3));draw=ImageDraw.Draw(sheet)
    with mujoco.Renderer(model,height=h,width=w) as r:
        for j,t in enumerate([24.56,25.59,26.85]):
            i=int(np.argmin(abs(seconds-t))); hits=state(i)
            k=int(np.argmin(abs(pts-t))); sheet.paste(Image.open(camera_cache/recorded[k][1]).resize((w,h)),(0,j*(h+28)))
            for c,(az,el) in enumerate([(148,-15),(240,-10),(310,-17),(32,-15)],1):
                r.update_scene(data,camera=cam(az,el),scene_option=opt)
                im=Image.fromarray(r.render())
                if hits:
                    pos=hits[0][2];x,y=pixel(r,pos,w,h);ImageDraw.Draw(im).ellipse((x-6,y-6,x+6,y+6),outline='red',width=2)
                x,y=c*w,j*(h+28);sheet.paste(im,(x,y));draw.text((x+5,y+h+3),f'{t} s   az {az} el {el}')
    sheet.save(here/'views.jpg')
