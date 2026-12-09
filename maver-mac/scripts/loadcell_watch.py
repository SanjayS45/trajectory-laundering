"""Read-only live view of one UMI gripper's fingertip load cells (raw ADC, 0..4095). Motors stay OFF.

    .venv/bin/python scripts/loadcell_watch.py --only 003L --seconds 30
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gt", HERE / "gripper_test.py")
gt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["003L", "003R"], required=True)
    ap.add_argument("--seconds", type=float, default=30)
    args = ap.parse_args()
    run_dir = gt.PROJECT / "runs" / f"loadcell_watch_{time.strftime('%Y%m%d_%H%M%S')}"
    (run_dir / "state").mkdir(parents=True)
    grips = gt.build("check", run_dir, run_dir / "state")          # allow_torque=False
    g = next(x for x in grips if x.name == args.only)
    for x in grips:
        if x is not g:
            x.close()
    lo, hi = [4096, 4096], [-1, -1]
    try:
        g.connect()
        print(f"{g.name}: motors OFF. Raw fingertip readings (left tip, right tip), every 0.5 s:", flush=True)
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            time.sleep(0.5)
            if g.last_s is None:
                continue
            v = (g.last_s[0].load_l, g.last_s[0].load_r)
            lo = [min(a, b) for a, b in zip(lo, v)]
            hi = [max(a, b) for a, b in zip(hi, v)]
            print(f"  {time.strftime('%H:%M:%S')}  left {v[0]:5d}   right {v[1]:5d}", flush=True)
    finally:
        g.close()
    print(f"range: left tip {lo[0]}..{hi[0]}, right tip {lo[1]}..{hi[1]}")


if __name__ == "__main__":
    main()
