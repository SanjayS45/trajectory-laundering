import os
from features import *
import mujoco
from scipy.spatial.transform import Rotation
model=mujoco.MjModel.from_xml_path(str(Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")) / "umi_gripper_right.xml"))
model.opt.gravity[:]=0
d=mujoco.MjData(model)
site=model.site('tcp_fixed').id
geom_ids=[model.geom(side+'_pad').id for side in ('l','r')]
vertices=[]
for gid in geom_ids:
 mesh=model.geom_dataid[gid];start=model.mesh_vertadr[mesh];vertices.append(model.mesh_vert[start:start+model.mesh_vertnum[mesh]].copy())
data=[]
times=np.linspace(t[0],t[-1],int(np.ceil((t[-1]-t[0])*25))+1)
enc=cols(['right_jaw_left_encoder_deg','right_jaw_right_encoder_deg'])
enc=np.column_stack([np.interp(times,t[np.isfinite(col)],col[np.isfinite(col)]) for col in enc.T])
for j,(tl,(l,r)) in enumerate(zip(times,enc)):
 opening=(l-r)*.5; shear=(l+r)*.5
 d.ctrl[:]=np.deg2rad([shear-(45.6-opening),shear+(45.6-opening)])
 mujoco.mj_step(model,d,nstep=round((.40 if j==0 else .04)/model.opt.timestep));mujoco.mj_forward(model,d)
 points=[]
 for k,gid in enumerate(geom_ids):
  v=(vertices[k]@d.geom_xmat[gid].reshape(3,3).T+d.geom_xpos[gid]-d.site_xpos[site])@d.site_xmat[site].reshape(3,3)
  # Ends of each contact pad in fixed tool coordinates, averaged across pad thickness.
  depth=v[:,2];lo,hi=depth.min(),depth.max();z=(depth-lo)/(hi-lo)
  points.extend([v[z<.12].mean(axis=0),v[z>.88].mean(axis=0)])
 data.append(points)
data=np.array(data)
np.savez(p/'landmarks.npz',t=times,pads=data)
f=np.load(p/'features.npy')
ix=[np.argmin(abs(times-v)) for v in f[:,0]];g=data[ix];mid=g.mean(axis=(1,2));mid=(g[:,1,:]+g[:,3,:])/2
for n,field,imagefield in [('depth-difference',g[:,1,2]-g[:,3,2],-(f[:,2]-f[:,5])),('opening',g[:,1,0]-g[:,3,0],f[:,4]-f[:,1]),('midpoint-x',mid[:,0],(f[:,1]+f[:,4])/2)]:
 print(n,'CAD range mm',np.round(np.percentile(field,[5,50,95])*1000,1),'pixel corr',pearsonr(field,imagefield).statistic)
for tt in [9.7,10,11,12,13,18,20.7,24.5]:
 i=np.argmin(abs(times-tt));print(tt,np.round(data[i]*1000,1).tolist())
