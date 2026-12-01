import os
from features import *
import sys,tempfile,mujoco
sys.path.insert(0,str(repo/'work/umi-demo'))
from replay import build,shift_support_height
run=Path(sys.argv[1]);f=json.loads((run/'run-fixture.json').read_text());s=np.load(run/'sim-states.npz')
with tempfile.TemporaryDirectory() as td:m=build(Path(os.environ.get("HUNTER_DIR", Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")))),f,Path(td)/'plant.xml')
shift_support_height(m,f,-5);d=mujoco.MjData(m);out=[]
v=list(csv.DictReader((run/'frame-review.csv').open()))
for i,q in enumerate(s['qpos']):
 d.qpos[:]=q;mujoco.mj_forward(m,d)
 b=d.body('entity_aquafina_bottle');axis=b.xmat.reshape(3,3)[:,2];seat=b.xpos+axis*.177
 out.append([v[i]['recording_time_s'],*seat,*axis])
np.savetxt(p/(sys.argv[2]+'.csv'),np.array(out,float),delimiter=',',header='time,x,y,z,nx,ny,nz')
