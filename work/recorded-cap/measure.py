"""Measure the integrated physics at the original source times and joint carry/lift criteria."""
import os
from pathlib import Path
import json,csv,sys,tempfile
import numpy as np
import mujoco
from features import repo,root,p
sys.path.insert(0,str(repo/'work/umi-demo'))
from replay import build,shift_support_height
for arg in sys.argv[1:]:
 run=Path(arg);fixture=json.loads((run/'run-fixture.json').read_text());report=json.loads((run/'feasibility.json').read_text())
 with (run/'frame-review.csv').open() as file:r=list(csv.DictReader(file))
 with tempfile.TemporaryDirectory() as tmp:m=build(Path(os.environ.get("HUNTER_DIR", Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")))),fixture,Path(tmp)/'plant.xml')
 shift_support_height(m,fixture,report['fixture_height_offset_mm']);d=mujoco.MjData(m);s=np.load(run/'sim-states.npz');n=m.geom('entity_aquafina_neck').id;c=m.geom('entity_aquafina_cap_shell').id
 pads=[m.geom('right_umi_'+side+'_pad').id for side in ('l','r')]
 ts=np.array([float(a['recording_time_s']) for a in r]);data=[]
 for i,t in enumerate(ts):
  d.qpos[:]=s['qpos'][i];d.eq_active[m.equality('cap_thread_engaged').id]=not s['cap_released'][i];mujoco.mj_forward(m,d)
  cg=d.geom_xpos[c];ng=d.geom_xpos[n];cn=d.geom_xmat[c].reshape(3,3)[:,2];nn=d.geom_xmat[n].reshape(3,3)[:,2]
  C=np.clip(cn@nn,-1,1);radius,h=m.geom_size[c,:2];mouth=ng+nn*m.geom_size[n,1];delta=cg-mouth
  axial=1000*(delta@nn-h*abs(C)-radius*np.sqrt(max(0,1-C*C)))
  lateral=1000*np.linalg.norm(delta-nn*(delta@nn));rad=1000*(m.geom_size[n,0]+max(radius,np.hypot(radius,h))) # conservative radial bound
  pairs=d.contact.geom[d.contact.dist<=0];cp=pairs[(pairs==c).any(axis=1)];flags=[(cp==pad).any() for pad in pads];held=all(flags) and s['cap_released'][i] and (axial>1 or lateral>rad+1)
  data.append([t,axial,lateral,*flags,s['cap_released'][i],held,np.rad2deg(float(r[i]['cap_yaw_rad'])),float(r[i]['cap_center_from_seat_mm'])])
 a=np.array(data);lift=(ts>=24.15)&(ts<=25.32);contact=(ts>=20.45)&(ts<=23.8);sel=lift & (a[:,6]>0)
 result=dict(peak_degrees_before_carry=float(a[ts<=24.2,7].max()),peak_degrees_during_task=float(a[(ts>=9)&(ts<=25.4),7].max()),release_s=report['cap_release_recording_s'],held_clear_samples=int(sel.sum()),carry_samples=int(lift.sum()),held_clear_s=ts[sel].tolist(),both_pad_samples_before_carry=int((a[contact,3]*a[contact,4]).sum()),pre_carry_samples=int(contact.sum()),at_24_66={'source_time_s':float(ts[np.argmin(abs(ts-24.66))]),'row':a[np.argmin(abs(ts-24.66))].tolist()},max_axial_while_held_clear_mm=float(a[sel,1].max()) if sel.any() else None,max_lateral_while_held_clear_mm=float(a[sel,2].max()) if sel.any() else None)
 (run/'grasp-metrics.json').write_text(json.dumps(result,indent=2));np.savetxt(run/'grasp-metrics.csv',a,fmt='%.5f',delimiter=',',header='source_s,cap_bottom_above_mouth_mm,cap_center_lateral_from_neck_mm,right_l_pad,right_r_pad,unlatched,held_clear,thread_guide_deg,center_from_seat_mm',comments='')
 print(run.name,json.dumps({k:v for k,v in result.items() if k!='held_clear_s'}))
