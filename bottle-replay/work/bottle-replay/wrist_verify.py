from pathlib import Path
import csv,json
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
import mujoco
work=Path(__file__).parent
out=work.parents[1]/'outputs/HexFellow wrist replay';run=work/'wrist-run'
rows=list(csv.DictReader((out/'tracking.csv').open())); raw=list(csv.DictReader((out.parent/'Bottle motion audit/bottle-full-timeline.csv').open()))
summary=json.loads((out/'run.json').read_text());conf=json.loads((out/'placement.json').read_text())
t=np.array([float(r['recording_s']) for r in rows])
src=np.array([float(r['seconds_from_first_pose']) for r in raw])
assert t[0]==src[0] and t[-1]==src[-1] and (np.diff(t)>0).all()
m = mujoco.MjModel.from_binary_path(str(run/'plant.mjb')) if (run/'plant.mjb').exists() else mujoco.MjModel.from_xml_path(str(run/'plant.xml'))
d = mujoco.MjData(m)
saved=np.load(run/'simulated_states.npz')
assert np.array_equal(t,saved['time']) and np.isfinite(saved['qpos']).all()
info={}
for side in ('left','right'):
    target=R.from_quat([[float(r[f'{side}_target_q{k}']) for k in 'xyzw'] for r in rows])
    actual=R.from_quat([[float(r[f'{side}_measured_q{k}']) for k in 'xyzw'] for r in rows])
    orig=R.from_quat([[float(r[f'{side}_raw_floor_q{k}']) for k in 'xyzw'] for r in raw])
    expected=Slerp(src,orig)(t)*R.from_quat(summary['tracker_to_tcp_xyzw'][side])
    assert np.max((expected.inv()*target).magnitude())<1e-6
    err=np.rad2deg((target.inv()*actual).magnitude())
    assert np.allclose(err,[float(r[f'{side}_angular_error_deg']) for r in rows])
    delta=np.degrees((actual[0].inv()*actual).magnitude())
    i=np.argmin(abs(t-6.8)); sin_elev=actual[i].as_matrix()[2,2]
    info[side]={'max_measured_rotation_relative_to_start_deg':float(delta.max()),'jaw_approach_elevation_at_6p8_deg':float(np.rad2deg(np.arcsin(sin_elev))),
                'median_orientation_error_deg':float(np.median(err)),'p95_orientation_error_deg':float(np.percentile(err,95))}
    for j in np.r_[np.arange(0,len(t),50),len(t)-1,i]:
        d.qpos[:]=saved['qpos'][j];mujoco.mj_forward(m,d)
        rot=R.from_matrix(d.site(side+'_tcp').xmat.reshape(3,3))
        assert np.degrees((rot.inv()*actual[j]).magnitude())<1.
both={s:[] for s in ('left','right')};tracking=[]
for j in range(0,len(t),5):
    d.qpos[:]=saved['qpos'][j];mujoco.mj_forward(m,d)
    b=d.body('entity_aquafina_bottle');cap=d.body('entity_aquafina_cap')
    pairs=[{m.geom(c.geom1).name,m.geom(c.geom2).name} for c in d.contact[:d.ncon]]
    for s,obj in [('left','entity_aquafina_silver_body'),('right','entity_aquafina_cap_shell')]:
        paired=all(any(obj in pair and any(name.startswith(f'{s}_jaw_{jaw}') for name in pair) for pair in pairs) for jaw in ('positive','negative'))
        if paired:both[s].append(float(t[j]))
    tilt=np.degrees(np.arccos(np.clip(b.xmat.reshape(3,3)[2,2],-1,1)))
    tracking.append([t[j],tilt,np.linalg.norm(d.site('right_tcp').xpos-cap.xpos)*1000])
a=np.array(tracking)
info['first_bottle_tilt_over_60deg_s']=float(a[np.where(a[:,1]>60)[0][0],0]) if any(a[:,1]>60) else None
info['poses_at_6p8']={'bottle_tilt_deg':float(a[np.argmin(abs(a[:,0]-6.8)),1]),'right_jaw_midpoint_to_cap_center_mm':float(a[np.argmin(abs(a[:,0]-6.8)),2])}
info['contact']={s:{'duration_approx_source_s':len(times)*np.median(np.diff(t))*5,'first_source_s':min(times) if times else None,'last_source_s':max(times) if times else None} for s,times in both.items()}
info['final_bottle_tilt_deg']=float(a[-1,1]);print(json.dumps(info,indent=2));(out/'alignment-check.json').write_text(json.dumps(info,indent=2)+'\n')
