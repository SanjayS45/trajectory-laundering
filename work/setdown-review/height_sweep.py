"""Change only table/initial object height relative to an identical recorded arm trajectory."""
import os
import csv, json, sys, tempfile
from pathlib import Path
import mujoco
import numpy as np
root=Path(__file__).resolve().parents[2]
repo=root
sys.path.insert(0,str(repo/'work/umi-demo'))
from replay import build, DEMO, place_lab_scene, simulate
from retarget import load_targets, Arm, STEMS
work=root/'work/setdown-review'
fixture=json.loads((DEMO/'fixture.json').read_text())
fixture['cap_thread']=dict(turns_to_release=1,lead_m_per_turn=.003)
reg=json.loads((DEMO/'registration.json').read_text())
record,x,r,jaw,missing=load_targets(DEMO/(fixture['recording']+'.csv.gz'),fixture,np.array(reg['T_base_tag']),25)
commands=np.loadtxt(DEMO/'sim-commands.csv',delimiter=',',skiprows=1)
end=len(record) if "--full" in sys.argv else np.searchsorted(record,33.1)
assert np.allclose(commands[:,1], record)
for dz in ([-.005] if "--full" in sys.argv else [-.005,.005]):
    out=work/(f'height-{dz:+.3f}' + ('-full' if '--full' in sys.argv else ''))
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as td: m=build(Path(os.environ.get("HUNTER_DIR", Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")))), fixture, Path(td)/'plant.xml')
    tag=np.eye(4);tag[:3,3]=fixture['sim_tag_xyz_m'];tag[2,3]+=dz
    place_lab_scene(m,fixture,tag)
    arms=[Arm(m,side,stem) for side,stem in zip(['left','right'],STEMS)]
    errs,obj,groups,angles,rates,jawerr,release=simulate(m,arms,commands[:end,0],x[:end],r[:end],commands[:end,2:],out,fixture['cap_thread'])
    with (out/'observations.csv').open('w') as f:
        writer=csv.writer(f, lineterminator='\n');writer.writerow(['source_s','bottle_tilt_deg','bottle_table_contact','cap_released','tool_table_contact'])
        for t,o,g in zip(record,obj,groups):
            writer.writerow([t,o[3],int('bottle / table' in g),int(o[5]),int('left tool / table' in g or 'right tool / table' in g)])
    print(dz,'first tip',record[np.where(obj[:,3]>45)[0][0]] if np.any(obj[:,3]>45) else None,'30.27',obj[np.argmin(abs(record-30.27)),3],flush=True)
