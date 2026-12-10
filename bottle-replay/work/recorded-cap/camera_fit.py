import os
from features import *
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
import mujoco
F=np.load(p/'features.npy');sample=F[(np.arange(len(F))%4==0)&(F[:,0]>=9)&(F[:,0]<24)]
m=mujoco.MjModel.from_xml_path(str(Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")) / "umi_gripper_right.xml"));m.opt.gravity[:]=0
d=mujoco.MjData(m);site=m.site('tcp_fixed').id
gids=[];hull=[]
for side in ('l','r'):
 mid=m.mesh(f'm_{side}_base__blue').id;gid=np.where(m.geom_dataid==mid)[0][-1];gids.append(gid)
 v=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]].copy();hull.append(v[ConvexHull(v).vertices])
z=[];obs=[];collect=[]
for row in sample:
 sec=row[0];ns,fn=min(frames,key=lambda v:abs((v[0]-origin)*1e-9-sec))
 hsv=cv2.cvtColor(cv2.imread(str(p/fn)),cv2.COLOR_BGR2HSV);mask=cv2.inRange(hsv,(83,83,75),(111,255,255));mask[:185]=mask[365:]=0;mask[:,:130]=mask[:,500:]=0
 n,lab,stats,cents=cv2.connectedComponentsWithStats(mask);boxes=[]
 for xpos in row[[1,4]]:
  k=min([k for k in range(1,n) if stats[k,4]>350],key=lambda i:abs(cents[i,0]-xpos))
  y,x=np.nonzero(lab==k);boxes.append(np.r_[np.percentile(x,[.3,99.7]),np.percentile(y,[.3,99.7])])
 l,r=row[11:13];d.ctrl[:]=np.deg2rad([(l+r)/2-(45.6-(l-r)/2),(l+r)/2+(45.6-(l-r)/2)])
 mujoco.mj_step(m,d,nstep=160);mujoco.mj_forward(m,d)
 val=[(v@d.geom_xmat[gid].reshape(3,3).T+d.geom_xpos[gid]-d.site_xpos[site])@d.site_xmat[site].reshape(3,3) for gid,v in zip(gids,hull)]
 z.append(val);obs.append(boxes);collect.append(sec)
vs=[np.stack([entry[i] for entry in z]) for i in range(2)];obs=np.array(obs);times=np.array(collect);train=times<16.5
base_R=np.array([[-1,0,0],[0,-np.cos(.65),-np.sin(.65)],[0,-np.sin(.65),np.cos(.65)]])
def extr(a):return R.from_rotvec(a[:3]).as_matrix()@base_R
def box(a):
 ans=[]
 for v in vs:
  cc=v@extr(a).T+a[3:6]
  im=a[6]*cc[:,:,:2]/cc[:,:,2:3]+[320,240];ans.append(np.stack([im[:,:,0].min(1),im[:,:,0].max(1),im[:,:,1].min(1),im[:,:,1].max(1)],1))
 return np.stack(ans,1)
a0=np.array([0,0,0,0,0,.14,330.]);res=least_squares(lambda a:(box(a)-obs)[train].ravel(),a0,loss='soft_l1',f_scale=2,bounds=([-.8,-.45,-.4,-.035,-.04,.05,125],[.8,.45,.4,.035,.04,.32,650]),max_nfev=700)
a=res.x;rot=extr(a)
print('camera',a,'world frame axes',rot,'MAE px train/test',np.mean(abs(box(a)-obs)[train]),np.mean(abs(box(a)-obs)[~train]))
for tt in [9.7,12.2,15.9,17.12,20.8,22,23.7]:
 i=np.argmin(abs(times-tt));print(round(times[i],2),'box pred',np.round(box(a)[i].ravel()),'observed',np.round(obs[i].ravel()))
# Center along camera ray and metric depth from across-cap width. Only use right-force supported frames.
def localize(ff):
 x,y,w,h=ff[:,7:11].T
 # Silhouette center is offset towards the near face by perspective. Small-angle approximation.
 uv=np.stack([x+(w-1)/2,y+(h-1)/2],1)
 dep=a[6]*.039/w
 return (np.column_stack([(uv-[320,240])*dep[:,None]/a[6],dep])-a[3:6])@rot
keep=(F[:,0]>=9.45)&(F[:,0]<18.4)&(F[:,13:].min(axis=1)>.65)&(F[:,9]>75)
loc=localize(F[keep]);print('center grip tool XYZ in mm percentiles',np.percentile(loc,[10,50,90],axis=0)*1e3)
keep2=(F[:,0]>20.45)&(F[:,0]<24.0)&(F[:,13:].min(axis=1)>.65);print('later',np.percentile(localize(F[keep2]),[10,50,90],axis=0)*1e3)
np.savez(p/'camera-fit.npz',rotation=rot,params=a,train=F[keep],tool_points=loc,all_points=localize(F),bounds_mae=[np.mean(abs(box(a)-obs)[train]),np.mean(abs(box(a)-obs)[~train])])
