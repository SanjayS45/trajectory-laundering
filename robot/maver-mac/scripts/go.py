"""Start one run on an already-loaded `replay_umi.py serve`: writes a job file (this IS the go-ahead).

    .venv/bin/python scripts/go.py                              # defaults
    .venv/bin/python scripts/go.py hold_below=0.09 pad_shift=0,0.05,0 duration=16
Keys: start_at duration cap_height hold_below yaw pad_z pad_shift(x,y,z in gripper axes: pointing,closing,top)
      mono_side_mm countdown reset grippers
"""
import json
import sys
import time
from pathlib import Path

job = {}
for a in sys.argv[1:]:
    k, v = a.split("=", 1)
    if "," in v:
        job[k] = [float(x) for x in v.split(",")]
    elif v.lower() in ("true", "false"):
        job[k] = v.lower() == "true"
    else:
        job[k] = float(v)
d = Path(__file__).resolve().parents[1] / "runs" / "replay_jobs"
d.mkdir(parents=True, exist_ok=True)
tmp = d / f".job_{time.time_ns()}.tmp"
tmp.write_text(json.dumps(job))
tmp.rename(d / f"job_{time.strftime('%H%M%S')}.json")
print(f"job queued: {job or 'defaults'}")
