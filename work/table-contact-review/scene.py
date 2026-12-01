import os
import csv
import json
import sys
import tempfile
from pathlib import Path
import mujoco
import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
team = root
run = root / "outputs/Recorded cap alignment/late-mid"
camera_cache = root / "work/recorded-cap"
sys.path.insert(0, str(team / "work/umi-demo"))
from replay import build, contact_categories, shift_support_height

fixture = json.loads((run/"run-fixture.json").read_text())
metrics = json.loads((run/"feasibility.json").read_text())
with tempfile.TemporaryDirectory() as tmp:
    model = build(Path(os.environ.get("HUNTER_DIR", Path(os.environ.get("HUNTER_DIR", root / "work/dec1-demo/hunter")))), fixture, Path(tmp)/"model.xml")
shift_support_height(model, fixture, metrics["fixture_height_offset_mm"])
data = mujoco.MjData(model)
cats = contact_categories(model)
states = np.load(run/"sim-states.npz")
with (run/"frame-review.csv").open() as f:
    rows = list(csv.DictReader(f))
seconds = np.array([float(x["recording_time_s"]) for x in rows])
np.testing.assert_allclose(states["time"], [float(x["replay_time_s"]) for x in rows], rtol=0, atol=.00001)
recorded = json.loads((camera_cache/"frames.json").read_text())["right"]
pts = np.array([(n-1795288293070772240)/1e9 for n,_ in recorded])
def state(i):
    data.qpos[:] = states["qpos"][i]
    data.eq_active[model.equality("cap_thread_engaged").id] = not states["cap_released"][i]
    mujoco.mj_forward(model,data)
    hits = []
    for contact in data.contact:
        ids = [int(v) for v in contact.geom]
        if contact.dist <= 0 and {cats[v] for v in ids} == {"right tool", "table"}:
            gid = next(v for v in ids if cats[v] == "right tool")
            hits.append((model.geom(gid).name,model.body(model.geom_bodyid[gid]).name,contact.pos.copy(),float(contact.dist)))
    return hits

if __name__ == "__main__":
    from collections import Counter
    print('tabletop center/top:',data.geom('entity_table_top').xpos,model.geom('entity_table_top').size)
    counts=Counter()
    for i in np.flatnonzero((seconds>24)&(seconds<27.35)):
        hits=state(i)
        counts.update(set((g,b) for g,b,_,_ in hits))
        if hits and (i%5==0 or not (state(i-1) and state(i+1))):
            print(i,round(seconds[i],3),[(g,b,xyz.round(3).tolist()) for g,b,xyz,_ in hits[:5]])
    print(counts)
