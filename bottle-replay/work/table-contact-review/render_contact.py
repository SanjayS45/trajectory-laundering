"""Compare original camera frames and stored MuJoCo states around the table contact."""
from functools import lru_cache
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from scene import *
from views import cam, opt, pixel

target = root / 'outputs/Recorded cap alignment'
video = target / 'table-contact-side-by-side.mp4'
still = target / 'table-contact-at-25-59s.jpg'
width, height, header, footer = 560, 420, 62, 86
size = (width*2+4, header+height+footer)
from review_font import font
bold, normal, label = font(22,True),font(17),font(15,True)
base='#15222d'; white='#f0f5fa'; soft='#c8d5df'; ochre='#ffd690'; marker='#ff5548'
contact_rows = [i for i,r in enumerate(rows) if 'right tool / table' in r['contacts_since_prior_waypoint']]
assert len(contact_rows)==33 and np.all(np.diff(contact_rows)==1)
start,end=seconds[contact_rows[0]],seconds[contact_rows[-1]]
assert 24.98<start<25.0 and 26.27<end<26.28

@lru_cache(maxsize=8)
def original(k):
    with Image.open(camera_cache/recorded[k][1]) as src:
        return src.resize((width,height),Image.Resampling.LANCZOS).convert('RGB')

camera=cam(148,-14,dist=.51,at=(.465,-.143,.735))
with mujoco.Renderer(model,height=height,width=width) as renderer:
    @lru_cache(maxsize=8)
    def simulated(j):
        hits=state(j)
        # The two saved panels are rendered at the actual source-camera and simulated sample times.
        renderer.update_scene(data,camera=camera,scene_option=opt)
        im=Image.fromarray(renderer.render())
        pen=ImageDraw.Draw(im)
        if hits:
            # Prefer a named pad contact where available. Keep the rendered pad visible.
            geom,body,pos,_=next((h for h in hits if h[0]=='right_umi_r_pad'),hits[0])
            assert body=='right_umi_r_base'
            px,py=pixel(renderer,pos,width,height)
            assert 20<px<width-20 and 20<py<height-20
            txt='Finger pad' if geom else 'Finger body'
            radius=12
            for color,thick in [('#321d1a',5),(marker,3)]:
                pen.ellipse((px-radius,py-radius,px+radius,py+radius),outline=color,width=thick)
            x,y=px+62,py+36
            if y>height-18:y=py-35
            pen.line((px+10,py+5,x-4,y),fill='#3d2422',width=4)
            pen.line((px+10,py+5,x-4,y),fill=marker,width=2)
            box=pen.textbbox((x,y),txt,font=label,anchor='lm')
            pen.rounded_rectangle((x-4,box[1]-4,box[2]+6,box[3]+4),radius=4,fill=base)
            pen.text((x,y),txt,font=label,fill=white,anchor='lm')
        return im,bool(hits)

    def compose(s, paused=False):
        k=int(np.argmin(abs(pts-s)));j=int(np.argmin(abs(seconds-pts[k])))
        skew=abs(seconds[j]-pts[k]);assert skew<.021
        im,hits=simulated(j)
        flagged=j in contact_rows
        assert not hits or flagged
        page=Image.new('RGB',size,base)
        page.paste(original(k),(0,header));page.paste(im,(width+4,header))
        pen=ImageDraw.Draw(page)
        for x,title,sub in [(15,'Original UMI recording','Right wrist camera'),(width+20,'HexFellow simulation','Same recording, viewed from the table')]:
            pen.text((x,6),title,font=bold,fill=white)
            pen.text((x,35),sub,font=normal,fill=soft)
        y=header+height+8
        pen.text((15,y),f'Recording   {pts[k]:.2f} s',font=bold,fill=white)
        pen.text((15,y+35),'Paused at contact' if paused else 'Half speed',font=normal,fill=soft)
        if hits: caption='Right finger touches the table'
        elif flagged: caption='Contact earlier in this 40 ms interval'
        elif j<contact_rows[0]: caption='Before table contact'
        else: caption='Right finger clear of the table'
        pen.text((width+20,y),caption,font=bold,fill=ochre if flagged else white)
        pen.text((width+20,y+35),f'Matched recording time   {seconds[j]:.2f} s',font=normal,fill=soft)
        return page
    fps=24
    chosen=25.59
    key=compose(chosen,True)
    key.save(still,quality=96)
    writer=imageio_ffmpeg.write_frames(str(video),size,fps=fps,codec='libx264',macro_block_size=1,
        output_params=['-crf','18','-movflags','+faststart'],ffmpeg_log_level='error')
    writer.send(None)
    timeline=np.arange(24.12,27.32,.5/fps)
    try:
        for s in timeline:
            writer.send(np.asarray(compose(s)))
            if s<chosen<=s+.5/fps:
                for _ in range(30):writer.send(np.asarray(key))
    finally:writer.close()
    print(video,'frames',len(timeline)+30,'duration',(len(timeline)+30)/fps,'s')
