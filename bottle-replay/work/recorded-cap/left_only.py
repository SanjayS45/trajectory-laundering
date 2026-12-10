import os
from features import *
import sys,tempfile,mujoco
sys.path.insert(0,str(repo/'work/umi-demo'))
from replay import build,shift_support_height,simulate
from retarget import Arm,STEMS,load_targets
run=root/'outputs/Cap removal/Recorded replay';f=json.loads((run/'run-fixture.json').read_text())
with tempfile.TemporaryDirectory() as td: m=build(Path(os.environ.get("HUNTER_DIR", Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")))),f,Path(td)/'plant.xml')
shift_support_height(m,f,-5)
for i in range(m.ngeom):
 if m.body(m.geom_bodyid[i]).name.startswith('right_umi_'):m.geom_contype[i]=0;m.geom_conaffinity[i]=0
for i in range(m.npair):
 assert 'aquafina' not in str(m.geom(m.pair_geom1[i]).name)+str(m.geom(m.pair_geom2[i]).name)
tag=np.array(json.loads((run/'registration.json').read_text())['T_base_tag']);tt,x,ori,j,_=load_targets(source,f,tag,25)
cmd=np.loadtxt(run/'sim-commands.csv',delimiter=',',skiprows=1);N=np.searchsorted(tt,30)
out=p/'left-only';out.mkdir(exist_ok=True)
arms=[Arm(m,s,stem) for s,stem in zip(('left','right'),STEMS)]
if not (out/'sim-states.npz').exists():simulate(m,arms,cmd[:N,0],x[:N],ori[:N],cmd[:N,2:],out,f['cap_thread'])
s=np.load(out/'sim-states.npz');d=mujoco.MjData(m);data=[]
for i,q in enumerate(s['qpos']):
 d.qpos[:]=q;mujoco.mj_forward(m,d)
 data.append([tt[i],*d.body('entity_aquafina_cap').xpos,*d.body('entity_aquafina_bottle').xmat.reshape(3,3)[:,2]])
np.savetxt(out/'cap.csv',data,delimiter=',',header='seconds,x,y,z,nx,ny,nz')
