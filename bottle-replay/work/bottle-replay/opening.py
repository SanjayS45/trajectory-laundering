import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import label,find_objects,binary_closing
root=Path(__file__).resolve().parents[2]
d=root/'work/umi-clip/20261121T224016Z'
origin=json.loads((root/'outputs/Bottle motion audit/audit.json').read_text())['time_origin_ns']
frames=[]; prev=None
for stamp,f in json.loads((d/'meta.json').read_text())['cams']['left']:
 t=(stamp-origin)/1e9
 if t>2.92:break
 im=Image.open(d/f);h,s,v=np.asarray(im.convert('HSV')).transpose(2,0,1)
 mask=(h>135)&(h<177)&(s>90)&(v>40)
 mask[130:,:]=False;mask[:,:40]=False;mask[:,340:]=False
 labels,n=label(binary_closing(mask,iterations=1))
 candidates=[]
 for idx,rect in enumerate(find_objects(labels),1):
  y,x=rect;w=x.stop-x.start;ht=y.stop-y.start
  if 12<=w<=125 and 4<=ht<=50 and w>ht*1.25:
   area=(labels[rect]==idx).sum()
   if area>50:candidates.append((area,(x.start+x.stop)/2,(y.start+y.stop)/2,w,rect))
 if not candidates:continue
 _,cx,cy,w,rect=max(candidates,key=lambda c:c[0] if prev is None else c[0]/(1+np.hypot(c[1]-prev[0],c[2]-prev[1])/50))
 prev=(cx,cy);frames.append([t,w])
 if len(frames)%5==1:
  print(round(t,2),w,round(cx),round(cy))
cols=np.array(frames);print(cols[-5:])
p0=np.median(cols[cols[:,0]<.35,1]);p1=cols[-1,1]
fraction=(1/p0-1/cols[:,1])/(1/p0-1/p1)
print('start/end widths in px, fraction at 0.6-second intervals',p0,p1,np.round(fraction[::9],2))
# Values are an image-scale timing cue only. They do not measure 3D translation.
from scipy.ndimage import median_filter
fraction=np.clip((1/p0-1/median_filter(cols[:,1],size=3,mode='nearest'))/(1/p0-1/p1),0,1)
fraction[0],fraction[-1]=0.,1.
np.savetxt(root/'outputs/HexFellow wrist replay/opening-progress.csv',np.c_[cols[:,0],cols[:,1],fraction],fmt=['%.9f','%d','%.7f'],delimiter=',',header='seconds_from_first_pose,cap_width_px,approach_fraction',comments='')
