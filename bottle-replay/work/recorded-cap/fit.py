"""Fit one rigid correction from pre-lift camera and bilateral contact observations."""
import os
from features import *
from scipy.spatial.transform import Rotation,Slerp
import sys,tempfile
sys.path.insert(0,str(repo/'work/umi-demo'))
from replay import build,shift_support_height,DEMO
from retarget import load_targets
import mujoco
run=root/'outputs/Cap removal/Recorded replay'
f=json.loads((run/'run-fixture.json').read_text());tag=np.array(json.loads((run/'registration.json').read_text())['T_base_tag'])
F=np.load(p/'features.npy');kin=np.load(p/'landmarks.npz')
with tempfile.TemporaryDirectory() as td:m=build(Path(os.environ.get("HUNTER_DIR", Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")))),f,Path(td)/'plant.xml')
shift_support_height(m,f,-5);d=mujoco.MjData(m);s=np.load(run/'sim-states.npz');states=s['qpos']
ts,X,Q,J,_=load_targets(source,f,tag,25);assert len(ts)==len(states)
baseline_cap=[];left_pad=[];left_rot=[]
for state in states:
 d.qpos[:]=state;mujoco.mj_forward(m,d)
 baseline_cap.append(d.body('entity_aquafina_cap').xpos.copy())
 left_pad.append(d.site('left_umi_tcp_fixed').xpos.copy());left_rot.append(d.site('left_umi_tcp_fixed').xmat.reshape(3,3).copy())
baseline_cap=np.array(baseline_cap);left_pad=np.array(left_pad);left_rot=np.array(left_rot)
# The model bottle is already held by the left hand here, prior to right-tool contact.
anchor=(ts>8.25)&(ts<8.70)
in_left=np.median(np.einsum('nji,nj->ni',left_rot[anchor],(baseline_cap-left_pad)[anchor]),axis=0)
seat_prediction=X[:,0]+Rotation.from_quat(Q[:,0]).apply(in_left)
def smooth(ys,sample_times):
 return np.column_stack([np.interp(sample_times,ts,col) for col in ys.T])
def fit(fr,refs,include_fixed=True):
 # Top-to-bottom extent of each visible cyan pad; image v increases toward the wrist.
 distal=(fr[:,2]+fr[:,5])/2;prox=(fr[:,3]+fr[:,6])/2;cap_center_v=fr[:,8]+.55*(fr[:,10]-1)
 fraction=np.clip((prox-cap_center_v)/(prox-distal),0,1)
 fitted=kin['pads'][np.argmin(abs(kin['t'][:,None]-fr[:,0][None,:]),axis=0)]
 lp,rp=(fitted[:,0]+fraction[:,None]*(fitted[:,1]-fitted[:,0])),(fitted[:,2]+fraction[:,None]*(fitted[:,3]-fitted[:,2]))
 spot=(lp+rp)/2
 # World-space target error for the visually identified material point, expressed in the recording tracker.
 U=Slerp(ts,Rotation.from_quat(Q[:,1]))(fr[:,0]); fix=smooth(X[:,1],fr[:,0]); target=smooth(refs,fr[:,0])
 raw=Rotation.from_quat(cols(['right_raw_floor_q'+k for k in 'xyzw']))
 world_tracker=Rotation.from_matrix(tag[:3,:3])*Slerp(t,raw)(fr[:,0])
 deltas=world_tracker.inv().apply(target-fix-U.apply(spot))
 return deltas,fraction,spot
good=(F[:,13:15].min(1)>.65)&(F[:,9]>75)&(F[:,9]<101)
train=F[good&(F[:,0]>9.45)&(F[:,0]<18.35)][::2]
test=F[good&(F[:,0]>20.45)&(F[:,0]<23.85)][::2]
delta,frac,spot=fit(train,seat_prediction)
testdelta,f2,s2=fit(test,seat_prediction)
offset=np.median(delta,axis=0)
def report_l2(ds):return np.round(1000*np.percentile(np.linalg.norm(ds,axis=1),[50,90]),1).tolist()
print('left anchor',in_left,'train,holdout count',len(train),len(test),'fraction',np.percentile(frac,[10,50,90]),'spot mm',np.median(spot,axis=0)*1000,'delta tracker mm',offset*1000,'train before/after',report_l2(delta),report_l2(delta-offset),'late before/after',report_l2(testdelta),report_l2(testdelta-offset))
f['tracker_to_grasp_local_m']['right']=(np.array(f['tracker_to_grasp_local_m']['right'])+offset).tolist()
(p/'camera-grasp-fixture.json').write_text(json.dumps(f,indent=2))
metadata=dict(train_times=train[:,0].tolist(),test_times=test[:,0].tolist(),frac_quantiles=np.percentile(frac,[10,50,90]).tolist(),late_frac=np.median(f2),landmark_m=np.median(spot,axis=0).tolist(),left_anchor_m=in_left.tolist(),delta_tracker_m=offset.tolist(),training_median_p90_mm=[report_l2(delta),report_l2(delta-offset)],heldout_median_p90_mm=[report_l2(testdelta),report_l2(testdelta-offset)])
(p/'grip-fit.json').write_text(json.dumps(metadata,indent=2))
