from pathlib import Path
import json,csv,cv2,numpy as np,gzip
from scipy.stats import pearsonr
p=Path(__file__).resolve().parent; root=p.parents[1];repo=root
origin=1795288293070772240
frames=json.loads((p/'frames.json').read_text())['right']
source=repo/'outputs/UMI mounted demo/UMI006_20261121T191133Z.csv.gz'
rows=list(csv.DictReader(gzip.open(source,'rt')))
t=np.array([float(v['seconds_from_first_pose']) for v in rows])
def cols(keys): return np.array([[float(v[k] or 'nan') for k in keys] for v in rows])
def observations():
 result=[]
 for ns,name in frames:
  sec=(ns-origin)*1e-9
  if not 8.6<=sec<=26:continue
  im=cv2.imread(str(p/name));hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
  mask=cv2.inRange(hsv,(83,83,75),(111,255,255)); mask[:185]=0;mask[365:]=0;mask[:, :130]=0;mask[:,500:]=0
  n,labels,stats,cents=cv2.connectedComponentsWithStats(mask)
  comps=sorted([k for k in range(1,n) if stats[k,4]>350],key=lambda k:-stats[k,4])
  left=[k for k in comps if 160<cents[k,0]<309];right=[k for k in comps if 333<cents[k,0]<485]
  if not left or not right:continue
  points=[]
  for k in [left[0],right[0]]:
   yy,xx=np.nonzero(labels==k);y0,y1=np.percentile(yy,[2,98]);points.append([xx.mean(),y0,y1])
  # Cap top and side are dark blue. Use pixels contiguous with the cap, between pads.
  cm=cv2.inRange(hsv,(100,90,32),(135,255,205)); cm[:180]=0;cm[333:]=0;cm[:,:int(cents[left[0],0])+8]=0;cm[:,int(cents[right[0],0])-8:]=0
  cs,_=cv2.findContours(cm,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);good=[c for c in cs if cv2.contourArea(c)>500]
  if not good:continue
  c=max(good,key=cv2.contourArea);cx,cy,cw,ch=cv2.boundingRect(c)
  if not (38<cw<130 and 24<ch<105):continue
  points=np.array(points);j=np.argmin(abs(t-sec));v=rows[j]
  result.append([sec,*points.ravel(),cx,cy,cw,ch,*[float(v['right_'+k]) for k in ['jaw_left_encoder_deg','jaw_right_encoder_deg','tip_left_force_N','tip_right_force_N']]])
 return np.array(result)
if __name__=='__main__':
 a=observations();np.save(p/'features.npy',a)
 print('rows',len(a))
 for row in a[::40]:print(np.round(row,1))
 shear=a[:,11:13].mean(axis=1);op=np.diff(a[:,11:13],axis=1).ravel()*-.5;uv=a[:,2]-a[:,5];gap=a[:,4]-a[:,1];cx=(a[:,4]+a[:,1])/2
 for ff in [uv,gap,cx]:
  print('corr shear/open',pearsonr(shear,ff).statistic,pearsonr(op,ff).statistic, np.percentile(ff,[10,50,90]))
