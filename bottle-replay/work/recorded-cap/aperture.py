import os
from features import *
from scipy.spatial import ConvexHull
from scipy.optimize import brentq
import mujoco
m=mujoco.MjModel.from_xml_path(str(Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")) / "umi_gripper_right.xml"));m.opt.gravity[:]=0;d=mujoco.MjData(m);site=m.site('tcp_fixed').id
ids=[m.geom(s+'_pad').id for s in ['l','r']];planes=[]
for g in ids:
 mesh=m.geom_dataid[g];pts=m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]];planes.append(ConvexHull(pts).equations)
point=np.array(json.loads((p/'grip-fit.json').read_text())['landmark_m'])
def gap(opening,shear):
 d.ctrl[:]=np.deg2rad([shear-(45.6-opening),shear+(45.6-opening)])
 mujoco.mj_step(m,d,nstep=170);mujoco.mj_forward(m,d)
 line_origin=d.site_xpos[site]+d.site_xmat[site].reshape(3,3)@point
 line_dir=d.site_xmat[site].reshape(3,3)[:,0];faces=[]
 for g,pl in zip(ids,planes):
  R=d.geom_xmat[g].reshape(3,3);a=pl[:,:3]@(R.T@line_dir);b=pl[:,:3]@(R.T@(line_origin-d.geom_xpos[g]))+pl[:,-1]
  hi=(-b[a>1e-8]/a[a>1e-8]).min();lo=(-b[a<-1e-8]/a[a<-1e-8]).max()
  if hi<lo-.001: raise ValueError('Contact slice misses pad')
  faces.append([lo,hi])
 return (faces[0][0]-faces[1][1])*1000
F=np.load(p/'features.npy');sel=F[(F[:,13:15].min(1)>.65)&(F[:,0]>9.45)&(F[:,0]<18.35)][::8]
bias=[]
for v in sel:
 ee=v[11:13];opening=(ee[0]-ee[1])*.5;shear=ee.mean()
 try:
  want=brentq(lambda o:gap(o,shear)-37.4,5,26,xtol=.035);bias.append(want-opening)
 except ValueError:continue
print('loaded samples',len(bias),'cue-conditional open bias deg',np.percentile(bias,[10,50,90]),'old free aperture mm', [(o,round(gap(o,-14),1)) for o in [7,10,12,14,16,20]])
(p/'opening.json').write_text(json.dumps({'sample_count':len(bias),'median_deg':float(np.median(bias)),'p10_p90_deg':np.percentile(bias,[10,90]).tolist()}))
