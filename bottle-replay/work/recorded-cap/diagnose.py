import os
from features import *
import sys,tempfile,mujoco
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(repo/'work/umi-demo'))
from replay import build,shift_support_height
for rr in sys.argv[1:]:
 run=Path(rr);f=json.loads((run/'run-fixture.json').read_text());s=np.load(run/'sim-states.npz');v=list(csv.DictReader((run/'frame-review.csv').open()));tt=np.array([float(a['recording_time_s']) for a in v])
 with tempfile.TemporaryDirectory() as td:m=build(Path(os.environ.get("HUNTER_DIR", Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")))),f,Path(td)/'p.xml')
 shift_support_height(m,f,-5);d=mujoco.MjData(m)
 print(run)
 for sec in [8.6,9.5,9.75,11,12.2,13.5,15.9,17.12,20.7,22,23.8,24.5]:
  j=np.argmin(abs(tt-sec));d.qpos[:]=s['qpos'][j];mujoco.mj_forward(m,d)
  cap=d.body('entity_aquafina_cap').xpos.copy();site=d.site('right_umi_tcp_fixed');relative=site.xmat.reshape(3,3).T@(cap-site.xpos)
  print(str(sec),np.round(relative*1000).astype(int),np.round(cap*1000).astype(int),round(float(v[j]['bottle_tilt_deg']),1),'touch',*(pad+'_pad on cap' in v[j]['contacts_since_prior_waypoint'] for pad in ['right_umi_l','right_umi_r']),round(float(v[j]['cap_yaw_rad'])*180/np.pi))
