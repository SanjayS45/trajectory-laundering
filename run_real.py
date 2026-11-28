"""Run the pipeline on real GenRobot recordings.

    .venv/bin/python run_real.py --download 4     # fetch 4 more Gen-EgoData samples
    .venv/bin/python run_real.py                  # process whatever is in data/genrobot

Uses the two GenRobot datasets that are public and ungated (verified
2026-11-28):

    genrobot2025/Das_sample_mcap_data   one 40 MB recording from the DAS handheld rig
    genrobot2025/Gen-EgoData            500 egocentric recordings, 4.2 h, ~95 MB each

The 10Kh-RealOmin-OpenData set named in the project brief is no longer public:
it disappeared from GenRobot's listing between 2026-11-23 and 11-26 and now
returns HTTP 401. Gen-HumanEgo (1,800+ h, 62.7 TB, gated) looks like its
successor.

Downloads take one sample per task category, so a small pull still spans
different motions. The robot is an open workspace (floor only): these
recordings are not Jenga demos and carry no object frame, so retargeting uses
the placement search.
"""

import argparse
import json
import os
import time
import urllib.request

import numpy as np

from trajlaunder import genrobot, pipeline
from trajlaunder.robot import Robot

DATA = "data/genrobot"
API = "https://huggingface.co/api/datasets/genrobot2025/Gen-EgoData"
FILE = "https://huggingface.co/datasets/genrobot2025/Gen-EgoData/resolve/main/"


def download(n: int):
    """Fetch n Gen-EgoData recordings, one per task category, skipping any
    already present."""
    with urllib.request.urlopen(API, timeout=60) as r:
        files = [s["rfilename"] for s in json.load(r)["siblings"]
                 if s["rfilename"].endswith(".mcap")]
    have = set(os.listdir(DATA)) if os.path.isdir(DATA) else set()
    by_task, picked = {}, []
    for f in files:
        task = "/".join(f.split("/")[:-1])
        by_task.setdefault(task, f)
    for task, f in by_task.items():
        local = "ego_" + task.split("/")[-1] + ".mcap"
        if local in have or len(picked) >= n:
            continue
        picked.append((f, local))
    os.makedirs(DATA, exist_ok=True)
    for remote, local in picked:
        t = time.time()
        urllib.request.urlretrieve(FILE + remote, os.path.join(DATA, local))
        mb = os.path.getsize(os.path.join(DATA, local)) / 1e6
        print(f"  downloaded {local:44s} {mb:6.1f} MB  ({time.time() - t:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", type=int, default=0)
    a = ap.parse_args()
    if a.download:
        download(a.download)

    robot = Robot()
    rows = []
    for f in sorted(os.listdir(DATA)):
        if not f.endswith(".mcap"):
            continue
        t0 = time.time()
        ep = genrobot.load_mcap(os.path.join(DATA, f))
        # The real pipeline end to end, not a hand-assembled subset, so a
        # FATAL verdict here means exactly what it means for the corpus.
        out = pipeline.process(ep, robot)
        before = out.gate_before
        good = [r for r in out.retargets if r.ok]
        rt = good[0] if good else (out.retargets[0] if out.retargets else None)
        p = ep.positions
        rows.append({
            "file": f, "rig": ep.meta.get("rig"), "seconds": round(ep.duration, 1),
            "rate_hz": round(ep.nominal_rate(), 2),
            "dropped_frames": ep.meta.get("seq_dropped_frames"),
            "extent_m": [round(float(v), 2) for v in p.max(0) - p.min(0)],
            "max_speed": round(float(np.nanmax(ep.speeds())), 2),
            "gate": before.verdict, "gate_reasons": before.reason_codes(),
            "bucket": out.bucket,
            "repairs": out.manifest_row()["repairs"],
            "retarget_ok": bool(good),
            "feasible_frac": round(rt.metrics["feasible_frac"], 3) if rt else 0,
            "max_condition": round(rt.metrics["max_condition"], 1) if rt else None,
            "proc_s": round(time.time() - t0, 1)})
        print(json.dumps(rows[-1]))

    lines = [f"Real GenRobot recordings: {len(rows)}\n",
             f"{'file':40s} {'rig':15s} {'sec':>5s} {'Hz':>5s} {'drop':>4s} "
             f"{'vmax':>5s} {'gate':>7s} {'bucket':>9s} {'retarget':>9s} "
             f"{'cond':>5s}  gate reasons -> repairs"]
    for r in rows:
        lines.append(
            f"{r['file'][:40]:40s} {str(r['rig']):15s} {r['seconds']:5.1f} "
            f"{r['rate_hz']:5.1f} {str(r['dropped_frames']):>4s} "
            f"{r['max_speed']:5.2f} {r['gate']:>7s} {r['bucket']:>9s} "
            f"{('OK ' if r['retarget_ok'] else 'FAIL') + format(r['feasible_frac'], '.2f'):>9s} "
            f"{str(r['max_condition']):>5s}  {','.join(r['gate_reasons']) or '-'}"
            f" -> {r['repairs'] or '-'}")
    n_ok = sum(r["retarget_ok"] for r in rows)
    lines += ["", f"retargeted to a fully feasible UR5 trajectory: {n_ok}/{len(rows)}"]
    report = "\n".join(lines)
    print("\n" + report)
    os.makedirs("results", exist_ok=True)
    with open("results/real_data_report.txt", "w") as fh:
        fh.write(report + "\n")
    with open("results/real_data.json", "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
