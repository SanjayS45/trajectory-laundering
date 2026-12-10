"""Compare the observed bottle motion and two table heights on the recording clock."""
import os
from contextlib import ExitStack
from functools import lru_cache
import csv
import json
from pathlib import Path
import tempfile
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scene import root,run,camera_cache,seconds,recorded
from replay import build,shift_support_height
from views import cam,opt

out=root/'outputs/Table height sensitivity'
frames=json.loads((camera_cache/'frames.json').read_text())['left']
pts=np.array([(ns-1795288293070772240)/1e9 for ns,name in frames])
w,h=400,300; header,footer=62,79;size=(3*w+8,header+h+footer+1)
from review_font import font
titles=font(21,True);sub=font(15);value=font(19,True)
camera=cam(27,-14,.49,(.434,-.091,.742))
@lru_cache(maxsize=4)
def source_frame(i):
    with Image.open(camera_cache/frames[i][1]) as f:
        return f.convert('RGB').resize((w,h),Image.Resampling.LANCZOS)
with ExitStack() as stack:
    trials=[]
    for folder in [run,out/'offset-minus-10']:
        f=json.loads((folder/'run-fixture.json').read_text());summary=json.loads((folder/'feasibility.json').read_text())
        with tempfile.TemporaryDirectory() as temp:
            m=build(Path(os.environ.get("HUNTER_DIR", Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")))),f,Path(temp)/'plant.xml')
        shift_support_height(m,f,summary['fixture_height_offset_mm'])
        with (folder/'frame-review.csv').open() as file: rows=list(csv.DictReader(file))
        np.testing.assert_array_equal([float(r['recording_time_s']) for r in rows],seconds)
        state=np.load(folder/'sim-states.npz');trials.append((m,mujoco.MjData(m),stack.enter_context(mujoco.Renderer(m,height=h,width=w)),state['qpos'],state['cap_released'],rows))
    @lru_cache(maxsize=8)
    def simulation(idx,j):
        m,d,r,q,release,rows=trials[idx]
        d.qpos[:]=q[j];d.eq_active[m.equality('cap_thread_engaged').id]=not release[j]
        mujoco.mj_forward(m,d)
        tilt=np.degrees(np.arccos(np.clip(d.body('entity_aquafina_bottle').xmat.reshape(3,3)[2,2],-1,1)))
        assert abs(tilt-float(rows[j]['bottle_tilt_deg']))<.01
        r.update_scene(d,camera=camera,scene_option=opt)
        return Image.fromarray(r.render()),tilt,rows[j]['contacts_since_prior_waypoint']
    def compose(sec,freeze=False):
        k=int(np.argmin(abs(pts-sec)));j=int(np.argmin(abs(seconds-pts[k])));assert abs(pts[k]-seconds[j])<.021
        img=Image.new('RGB',size,'#182630');pen=ImageDraw.Draw(img)
        img.paste(source_frame(k),(0,header))
        y=header+h+9
        pen.text((12,6),'Original UMI recording',font=titles,fill='#f4f8fa')
        pen.text((12,35),'Left wrist camera, looking at the bottle',font=sub,fill='#c4d3df')
        pen.text((12,y),'Bottle stays between the left pads',font=value,fill='#a9ead9')
        pen.text((12,y+34),f'Recording  {pts[k]:.2f} s   ·   '+('Paused' if freeze else 'Half speed'),font=sub,fill='#d1dce3')
        for idx,title in enumerate(['Table as shown','Table 5 mm lower']):
            x=(idx+1)*(w+4);im,tilt,contacts=simulation(idx,j);img.paste(im,(x,header))
            pen.text((x+12,6),title,font=titles,fill='#f4f8fa')
            pen.text((x+12,35),f'Same robot commands   ·   {seconds[j]:.2f} s',font=sub,fill='#c4d3df')
            pen.text((x+12,y),f'Bottle tilt   {tilt:.1f}° from upright',font=value,fill='#ffd59b' if tilt>45 else '#a9ead9')
            if 'cap / right tool' in contacts: status='Right tool touching cap'
            elif 'right tool / table' in contacts: status='Right tool touching table'
            else: status='Right tool clear of cap and table'
            pen.text((x+12,y+34),status,font=sub,fill='#d1dce3')
        return img
    still=compose(24.83,True);still.save(out/'bottle-tip-at-24-83s.jpg',quality=96)
    fps=24;ts=np.arange(23.6,26.8,.5/fps)
    writer=imageio_ffmpeg.write_frames(str(out/'bottle-tip-at-two-heights.mp4'),size,fps=fps,codec='libx264',macro_block_size=1,output_params=['-crf','19','-movflags','+faststart'],ffmpeg_log_level='error');writer.send(None)
    try:
        for s in ts:
            writer.send(np.asarray(compose(s)))
            if s<24.83<=s+.5/fps:
                for _ in range(30): writer.send(np.asarray(still))
    finally: writer.close()
    print(len(ts)+30,'frames')
