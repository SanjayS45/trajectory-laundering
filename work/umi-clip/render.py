from pathlib import Path
from bisect import bisect_right
from functools import lru_cache
import json, math, subprocess, sys, wave
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import imageio_ffmpeg
ROOT=Path(__file__).resolve().parent
cfg=json.loads(Path(sys.argv[1]).read_text())
force_overlay=cfg.get('force_overlay',False)
pad_centers=json.loads((ROOT/'pad-centers.json').read_text()) if force_overlay else {}
pieces=[ROOT/n for n in cfg['pieces']]
metas=[json.loads((d/'meta.json').read_text()) for d in pieces]
origin=metas[0]['audio_start']+round(cfg['start']*1e9)
duration=cfg['duration']; fps=24; n=round(duration*fps)
def sec(ns):return (np.asarray(ns)-origin)/1e9
def sensor(name):
    a=np.concatenate([np.load(d/(name+'.npy')) for d in pieces])
    a=a[np.argsort(a[:,0])]; a[:,0]=sec(a[:,0]); return a
cam_times={}; cam_files={}
for k in ['head','right','left']:
    items=sorted((t,d/name) for d,m in zip(pieces,metas) for t,name in m['cams'].get(k,[]))
    cam_times[k]=sec([t for t,name in items]) if items else []; cam_files[k]=[name for t,name in items]
sides={}
pose=sensor('pose')
for side,col in [('left',1),('right',5)]:
    s=sensor(side)
    if not len(s):continue
    pos=pose[:,col:col+3].copy()
    locked=pose[:,col+3].astype(bool)&np.isfinite(pos).all(axis=1)
    pos[~locked]=np.nan
    mask=(pose[:,0]>=0)&(pose[:,0]<duration)&locked
    if mask.any():disp=np.linalg.norm(pos-pos[np.where(mask)[0][0]],axis=1)*100
    else:disp=np.full(len(pos),np.nan)
    sides[side]=[(s[:,0],s[:,column]) for column in (1,2,3,4)]
    sides[side].append((pose[:,0],disp))
rate=48000
signal=np.zeros(round(n/fps*rate),dtype='<i2')
for d,m in zip(pieces,metas):
    with wave.open(str(d/'audio.wav'),'rb') as wf: a=np.frombuffer(wf.readframes(wf.getnframes()),dtype='<i2')
    i=round((m['audio_start']-origin)*rate/1e9); left=max(0,i);right=min(len(signal),i+len(a))
    if right>left:signal[left:right]=a[left-i:right-i]
audio_file=ROOT/'cut.wav'
with wave.open(str(audio_file),'wb') as wf:
    wf.setparams((1,2,rate,0,'NONE',''));wf.writeframes(signal.tobytes())

W,H=1440,884 if force_overlay else 1056
cream='#F8F8F3';ink='#192B31'; muted='#53676A'; line='#DBE2DD'
side_colors={'left':'#007C7D','right':'#C45224'}
fontbase=Path('/System/Library/Fonts/Supplemental')
def ft(size,bold=False):return ImageFont.truetype(str(fontbase/('Arial Bold.ttf' if bold else 'Arial.ttf')),size)
def txt(draw,xy,s,sz,col=ink,bold=False,anchor=None):draw.text(xy,s,font=ft(sz,bold),fill=col,anchor=anchor)
canvas=Image.new('RGB',(W,H),cream); dr=ImageDraw.Draw(canvas)
txt(dr,(28,16),cfg['title'],39,bold=True)
date=datetime.strptime(cfg['pieces'][0][:8],'%Y%m%d').strftime('%b %d, %Y')
txt(dr,(30,69),f"{cfg['kit']}   /   {date}   /   Handheld UMI demonstration",19,muted)
txt(dr,(1408,33),'ELAPSED',15,muted,True,'ra')
# Three equally sized views preserve the full camera frame.
camkeys=[k for k in ['left','right'] if len(cam_times[k])]
labels={'left':'Left gripper camera','right':'Right gripper camera'}
tile_w=(W-84)//3;tile_h=310
camrect={}
for j,k in enumerate(camkeys):
    x=30+j*(tile_w+12)
    camrect[k]=(x,102,tile_w,tile_h);dr.rectangle((x,102,x+tile_w,102+tile_h),fill='#1A2528')
    txt(dr,(x,422),labels[k],19,ink,True)
px=30+2*(tile_w+12)
dr.rectangle((px,102,px+tile_w,102+tile_h),fill='#EFF3EF')
txt(dr,(px,422),'Tracked paths in the floor frame',19,ink,True)
# Common scale, relative to each tracker at the start of the clip.
paths={}
for side,col in [('left',1),('right',5)]:
    select=(pose[:,0]>=0)&(pose[:,0]<=duration)&pose[:,col+3].astype(bool)
    times=pose[select,0]; points=pose[select][:,[col,col+2]].copy()
    points=(points-points[0])*100
    paths[side]=(times,points)
allpoints=np.concatenate([v[1] for v in paths.values()])
low=np.min(allpoints,axis=0);high=np.max(allpoints,axis=0)
cx=px+tile_w/2; cy=245
scale=min((tile_w-83)/(high[0]-low[0]+5), (tile_h-80)/(high[1]-low[1]+5))
mid=(high+low)/2
def path_pixel(a,b):
    return round(cx+(a-mid[0])*scale),round(cy-(b-mid[1])*scale)
for axis in [0,1]:
    for v in range(-50,55,5):
        if axis==0:
            x,_=path_pixel(v,0)
            if px+12<x<px+tile_w-12:
                dr.line((x,117,x,355), fill='#C4D2CB' if v==0 else '#DCE5DE')
        else:
            _,y=path_pixel(0,v)
            if 116<y<355:
                dr.line((px+12,y,px+tile_w-12,y), fill='#C4D2CB' if v==0 else '#DCE5DE')
path_pixels={}
for side,(times,points) in paths.items():
    pts=[path_pixel(*pt) for pt in points]
    path_pixels[side]=pts
    dr.line(pts,fill={'left':'#A7C9C2','right':'#E2C3AE'}[side],width=2)
txt(dr,(px+15,365),'Each path starts at zero',16,ink,True)
txt(dr,(px+15,388),'X right   /   Z up   /   5 cm grid',15,muted)
dr.line((28,456,W-28,456),fill=line,width=2)
for label,x in [('Left gripper',1088),('Right gripper',1248)]:
    dr.line((x,476,x+22,476),fill=side_colors[label.split()[0].lower()],width=4)
    txt(dr,(x+30,464),label,17,ink)
txt(dr,(30,465),'Synchronized measurements',21,ink,True)
L,R=286,1400
axesrows=[(517,584),(603,670),(689,756),(775,842),(861,928),(947,1000)]
names=[('Left fingertip force','Newtons'),('Right fingertip force','Newtons'),
       ('Left jaw encoder','Angle in degrees'),('Right jaw encoder','Angle in degrees'),
       ('Hand displacement','Distance from start  ·  cm'),('Microphone','Recorded sound level')]
first_series=2 if force_overlay else 0
if force_overlay:
    names=names[first_series:]
    axesrows=[(517,584),(603,670),(689,756),(775,828)]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':muted,'ytick.color':muted,'xtick.color':muted,'axes.edgecolor':line})
fig=plt.figure(figsize=(W/100,H/100),dpi=100,facecolor=cream)
fig.patch.set_alpha(0)
chart_info=[]
paired_axes=[]
for idx,(y0,y1) in enumerate(axesrows):
    txt(dr,(30,y0+3),names[idx][0],23,ink,True)
    txt(dr,(30,y0+35),names[idx][1],17,muted)
    ax=fig.add_axes([L/W,(H-y1)/H,(R-L)/W,(y1-y0)/H],facecolor='none')
    for sp in ax.spines.values():sp.set_visible(False)
    ax.set_xlim(0,duration)
    step=5 if duration>=16 else 2
    ticks=np.arange(0,duration+.005,step)
    ax.set_xticks(ticks)
    ax.grid(axis='x',color='#D4DFDA',linewidth=.9)
    ax.tick_params(axis='both',length=0,pad=8)
    ax.tick_params(labelbottom=idx==len(axesrows)-1)
    if idx<len(axesrows)-1:
        for side,series in sides.items():
            t,v=series[idx+first_series];sel=(t>=0)&(t<=duration);ax.plot(t[sel],v[sel],color=side_colors[side],lw=1.6,alpha=.95)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=2))
        ax.grid(axis='y',color='#E1E7E1',linewidth=.7)
        if idx+first_series<4:
            paired_axes.append(ax)
        chart_info.append(ax.get_ylim())
    else:
        edges=np.linspace(0,len(signal),min(1600,len(signal))+1).astype(int)
        norm=signal.astype(float)/32768
        lo=np.minimum.reduceat(norm,edges[:-1]);hi=np.maximum.reduceat(norm,edges[:-1])
        xx=(edges[:-1]+edges[1:])/(2*rate)
        ax.fill_between(xx,lo,hi,color='#486978',linewidth=.5)
        v=max(.0002,np.max(np.abs([lo,hi]))); ax.set_ylim(-v*1.03,v*1.03)
        ax.set_yticks([])
        ax.set_xticklabels([f'{q:g} s' for q in ticks])
for a,b in zip(paired_axes[::2],paired_axes[1::2]):
    limits=(min(a.get_ylim()[0],b.get_ylim()[0]),max(a.get_ylim()[1],b.get_ylim()[1]))
    a.set_ylim(*limits)
    b.set_ylim(*limits)
fig.canvas.draw()
overlay=Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
canvas.paste(overlay,mask=overlay.getchannel('A'));plt.close(fig)
@lru_cache(maxsize=15)
def load_img(path,w,h):
    with Image.open(path) as im:return ImageOps.contain(im,(w,h),Image.Resampling.LANCZOS).convert('RGB')
def draw_forces(draw,camera,path,camera_time,origin_xy,shot_size):
    sensor_times=sides[camera][0][0]
    sample=int(np.searchsorted(sensor_times,camera_time))
    candidates=[i for i in (sample-1,sample) if 0<=i<len(sensor_times)]
    sample=min(candidates,key=lambda i:abs(sensor_times[i]-camera_time))
    ox,oy=origin_xy
    sw,sh=shot_size
    scale_x,scale_y=sw/450,sh/338
    tips=pad_centers[str(path.relative_to(ROOT))]
    for channel,(pad_x,pad_y,confidence) in enumerate(tips):
        center_x,center_y=ox+round(pad_x*scale_x),oy+round(pad_y*scale_y)
        width,height=93,46
        left_tip=channel==0
        bx=center_x-width-12 if left_tip else center_x+12
        bx=max(ox+4,min(bx,ox+sw-width-4))
        by=min(oy+sh-height-4,center_y+27)
        anchor=(bx+width-10 if left_tip else bx+10,by+2)
        reading=sides[camera][channel][1][sample]
        label=f'{reading:.2f} N' if np.isfinite(reading) and abs(sensor_times[sample]-camera_time)<.025 else '—'
        if confidence>=.45:
            draw.line([(center_x,center_y),anchor],fill='#172B31',width=4)
            draw.line([(center_x,center_y),anchor],fill='white',width=2)
            draw.ellipse((center_x-4,center_y-4,center_x+4,center_y+4),fill=side_colors[camera],outline='white',width=2)
        draw.rounded_rectangle((bx,by,bx+width,by+height),radius=7,fill='#15282F',outline='white',width=1)
        txt(draw,(bx+8,by+4),'LEFT TIP' if left_tip else 'RIGHT TIP',12,'#C8DDD8',True)
        txt(draw,(bx+8,by+18),label,21,'white',True)
def frame(t):
    im=canvas.copy();d=ImageDraw.Draw(im)
    txt(d,(1408,55),f'{t:05.2f} s',27,ink,True,'ra')
    for k in camkeys:
        ts=cam_times[k];j=bisect_right(ts,t)-1
        x,y,w,h=camrect[k]
        if j<0 or t-ts[j]>.28:
            txt(d,(x+w/2,y+h/2),'Awaiting camera frame',18,'#FFFFFF',anchor='mm')
            continue
        path=cam_files[k][j]
        shot=load_img(path,w,h)
        xy=(x+(w-shot.width)//2,y+(h-shot.height)//2)
        im.paste(shot,xy)
        if force_overlay:
            draw_forces(d,k,path,ts[j],xy,shot.size)
    for side,(times,_) in paths.items():
        j=bisect_right(times,t)-1
        if j<0:continue
        pts=path_pixels[side]
        a=max(0,bisect_right(times,t-1.6)-1)
        if j>a:d.line(pts[a:j+1],fill=side_colors[side],width=4)
        xx,yy=pts[j];d.ellipse((xx-6,yy-6,xx+6,yy+6),fill=side_colors[side],outline='white',width=2)
    x=round(L+(R-L)*t/duration)
    for y0,y1 in axesrows:d.line((x,y0,x,y1),fill='#263B43',width=2)
    d.polygon([(x-5,510),(x+5,510),(x,517)],fill=ink)
    return im
out=ROOT.parent.parent/'outputs'/cfg['name']
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(fps),'-i','pipe:0','-i',str(audio_file),'-map','0:v','-map','1:a','-c:v','libx264','-preset','veryfast','-crf','18','-threads','4','-pix_fmt','yuv420p','-af','volume=18dB','-c:a','aac','-b:a','128k','-movflags','+faststart',str(out)]
proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
for i in range(n):
    img=frame(i/fps)
    if i==round(cfg['still']*fps):img.save(ROOT/'preview.jpg',quality=88)
    proc.stdin.write(img.tobytes())
proc.stdin.close()
if proc.wait()!=0:raise RuntimeError('Video encode failed')
print(out,chart_info,flush=True)
