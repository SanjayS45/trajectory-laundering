"""Read-only setup check or offline repeat with saved files. Never creates a robot session."""
from pathlib import Path
import argparse
import json
import math
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PY = str(ROOT / ".venv/bin/python")
SCRIPTS = ROOT / "scripts"


def snapshot(row):
    from hexfellow_deploy.robot.joints import LEFT, RIGHT, LIFT
    for device in ("left","right","theta","base"):
        item = row["devices"][device]
        age = item["age_ms"]
        if not isinstance(age, (int,float)) or not 0 <= age <= 100 or item.get("parking_stop"):
            raise ValueError(f"{device} has stale telemetry or reports a stop")
    j = {LIFT:row["lift_m"]}
    for names, key in ((LEFT,"left_rad"),(RIGHT,"right_rad")):
        if len(row[key]) != len(names):
            raise ValueError(f"Incomplete joint readings for {key}")
        j.update(zip(names,row[key]))
    if not all(type(v) in (float,int) and math.isfinite(v) for v in j.values()):
        raise ValueError("Invalid joint or lift measurement")
    return {"measured":{"joint_positions":j}}


def no_session():
    if (RUNS/"current_session.json").exists():
        raise ValueError("An active or unresolved robot session exists. Stop here and ask the operator.")


def capture(a,out):
    from lab_check import MAVER, inspect_setup, check_battery
    if not a.cap_height or not .12 <= a.cap_height <= .35 or not a.table_z or not 0 < a.table_z < 2:
        raise ValueError("Measure the table and cap heights in metres first.")
    no_session()
    interface = inspect_setup(a.interface)
    no_session()
    subprocess.run([MAVER,"monitor","-i",interface,"--seconds","3","--output",str(out)],
                   cwd=ROOT,check=True,timeout=45,stdout=subprocess.DEVNULL)
    rows = (out/"monitor.jsonl").read_text().splitlines()
    if not rows:
        raise ValueError("No live state received")
    row = json.loads(rows[-1])
    check_battery(row)
    sample = snapshot(row)
    control = out/"snapshot.jsonl"
    control.write_text(json.dumps(sample,allow_nan=False)+"\n")
    no_session()
    # Explicit lift avoids querying an API or falling back to a previous session log.
    result = subprocess.run([PY,str(SCRIPTS/"bottle_vision.py"),"locate","--lift",str(row["lift_m"]),
                             "--cap-height",str(a.cap_height),"--out",str(out/"vision")],
                            cwd=ROOT,capture_output=True,text=True,timeout=60)
    print(result.stdout.split("replay with:")[0])
    if result.returncode:
        raise ValueError("Camera check stopped. "+result.stderr.strip()[-400:])
    return control,out/"vision/bottle.json"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",action="store_true",help="read-only monitor and new head-camera location")
    p.add_argument("-i","--interface")
    p.add_argument("--table-z",type=float)
    p.add_argument("--cap-height",type=float)
    p.add_argument("--edge-m",type=float,default=.30)
    p.add_argument("--control",type=Path)
    p.add_argument("--bottle",type=Path)
    p.add_argument("--hunter",type=Path,default=os.environ.get("HUNTER_DIR"))
    p.add_argument("--simulate",action="store_true",help="also run the contact comparison and render it")
    a=p.parse_args()
    if not a.hunter or not all((a.hunter/f).exists() for f in ("umi_gripper.xml","umi_gripper_right.xml","meshes")):
        p.error("Set HUNTER_DIR to the folder with the two UMI gripper XML files and meshes")
    if (bool(a.control)!=bool(a.bottle) or (a.capture and a.control) or (a.cap_height and not a.capture)):
        p.error("Use --capture with measurements, or provide a matched --control and --bottle pair.")
    no_session()
    out=RUNS/time.strftime("recheck_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    print(f"Read-only setup rehearsal. No robot commands. Results in {out}",flush=True)
    if a.capture:
        control,bottle=capture(a,out)
    else:
        control=a.control or RUNS/"robot_api_20261210_134023/control.jsonl"
        bottle=a.bottle or RUNS/"replay_20261210_134030/bottle.json"
        print("Saved files only. This does not check current equipment.",flush=True)
    combined={}
    for mount in ("nominal","cad"):
        no_session()
        cmd=[PY,str(SCRIPTS/"lab_rehearsal.py"),"--control",str(control.resolve()),
             "--bottle",str(bottle.resolve()),"--hunter",str(a.hunter.resolve()),"--edge-m",str(a.edge_m),
             "--mount",mount,"--out",str(out/mount)]
        if a.table_z is not None:
            cmd+=["--table-z",str(a.table_z)]
        if not a.simulate:
            cmd+=["--check-only"]
        subprocess.run(cmd,cwd=ROOT,check=True)
        report=json.loads((out/mount/"check.json").read_text())
        combined[mount]=dict(ik=report["ik"],finger_issues=report["unmodified_finger_issues"],
                             source=report["source"],location=report["location"])
    (out/"comparison.json").write_text(json.dumps(combined,indent=2,allow_nan=False)+"\n")
    if a.simulate:
        no_session()
        subprocess.run([PY,str(SCRIPTS/"render_rehearsal.py"),str(out/"nominal"),str(out/"cad"),
                        str(out/"comparison.mp4")],cwd=ROOT,check=True)
    print("Physical replay remains blocked. Check the controller, measured pad transform and first grasp with the operator.")
    print("Results",out)


if __name__=="__main__":
    try:
        main()
    except (KeyError,OSError,ValueError,subprocess.SubprocessError) as exc:
        sys.exit(f"Check stopped. No replay requested. {exc}")
