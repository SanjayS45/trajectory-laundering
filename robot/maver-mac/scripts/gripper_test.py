"""Test the two UMI grippers (003L left, 003R right) with umi_gripper_driver, unchanged.

    .venv/bin/python scripts/gripper_test.py sim      # software grippers only (no hardware)
    .venv/bin/python scripts/gripper_test.py check    # real boards: connect + all startup checks, motors stay OFF
    .venv/bin/python scripts/gripper_test.py open --only 003R   # open one gripper wide (33 deg per finger, the
                                                      # driver's park), then torque off; no closing at all
    .venv/bin/python scripts/gripper_test.py contact --jaws-empty --only 003L   # touch check from 8, 8, then 33 deg
    .venv/bin/python scripts/gripper_test.py move --jaws-empty   # real motors: startup (incl. slow close to
                                                      # contact), open/close/shear moves, park open, torque off

`move` turns servo torque on. The driver has NO firmware watchdog: if this program or the USB link dies with torque
on, the servos hold their last goal at full strength until 12 V is cut (the base E-stop). Keep it within reach.
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
sys.path.insert(0, str(ROOT))

from umi_gripper_driver import config, driver, facts, port, sim_board  # noqa: E402

# Small test moves: (opening deg, shear deg). Opening is per finger, positive = open; contact is about -2.5 deg.
MOVES = [(10.0, 0.0), (20.0, 0.0), (10.0, 0.0), (15.0, 8.0), (15.0, -8.0), (15.0, 0.0)]


def build(mode, run_dir, state_dir, speed_cap_pct=None, only=None):
    extra = {} if speed_cap_pct is None else dict(speed_cap_pct=speed_cap_pct)
    cfg = config.DriverConfig.load(None, state_dir=str(state_dir), **extra,
                                   contact_check_at_startup=(mode == "move"))
    grips, world = [], sim_board.SimWorld() if mode == "sim" else None
    for f in facts.GRIPPERS.values():                  # 003L, then 003R
        if only and f.name != only:
            continue                                   # --only: don't look for (or open) the other board
        if mode == "sim":
            board = sim_board.SimBoard(world, f, start_opening=15.0)
            factory = (lambda b=board: sim_board.SimTransport(b))
        else:
            path = port.find_port(f.uid)
            factory = (lambda p=path: port.TtyTransport(p))
        grips.append(driver.Gripper(f, cfg, factory, str(run_dir), allow_torque=(mode != "check")))
    return grips


def short(rep):
    keep = {k: rep.get(k) for k in ("name", "role", "problems", "torque_on", "encoders", "loads", "link", "contact")}
    for sid in (1, 2):
        s = rep.get(f"servo{sid}")
        if s:
            keep[f"servo{sid}"] = {k: s.get(k) for k in ("deg", "minus_encoder", "volt", "temp", "load_pct", "torque")}
    return keep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sim", "check", "open", "contact", "move"])
    parser.add_argument("--speed-cap", type=float, default=None,
                        help="speed cap %% (default the driver's 9 = 30 deg/s; 1.25 = the old 4.4 deg/s)")
    parser.add_argument("--starts", default="8,8,33", help="contact stage: openings to close from, in order")
    parser.add_argument("--only", choices=["003L", "003R"], help="use one gripper only")
    parser.add_argument("--jaws-empty", action="store_true", help="a person confirms both jaws are empty")
    args = parser.parse_args()
    if args.stage in ("move", "contact") and not args.jaws_empty:
        raise SystemExit("move turns the motors on: confirm the jaws are empty with --jaws-empty")
    run_dir = PROJECT / "runs" / f"gripper_{args.stage}_{time.strftime('%Y%m%d_%H%M%S')}"
    state_dir = run_dir / "state"
    state_dir.mkdir(parents=True)
    print({"sim": "stage sim: software grippers", "check": "stage check: motors stay off"}.get(
        args.stage, f"stage {args.stage}: MOTORS ON"), flush=True)
    grips = build(args.stage, run_dir, state_dir, args.speed_cap, only=args.only)
    results, ok = {}, True
    try:
        for g in grips:
            if args.stage in ("open", "contact"):
                # Opening only: torque on at the present position (no jump), no close-to-contact check.
                rep = g.startup(jaws_empty=True)
            elif args.stage == "check":
                g.connect()
                rep = g.check()
            else:
                rep = g.startup(jaws_empty=True)
            results[g.name] = short(rep)
            print(json.dumps(results[g.name]), flush=True)
            if rep.get("problems"):
                ok = False
        if args.stage == "open" and ok:
            for g in grips:
                t = time.monotonic()
                g.move_to(driver.PARK_DEG, 0.0, timeout_s=30)
                jaw = g.measured_jaw()
                print(f"{g.name}: opened to {jaw[0]:+.2f} deg (shear {jaw[1]:+.2f}) in {time.monotonic() - t:.1f} s",
                      flush=True)
        if args.stage == "contact" and ok:
            for g in grips:
                for start in [float(x) for x in args.starts.split(",")]:
                    g.move_to(start, 0.0, timeout_s=30)
                    res = g.contact_check()            # releases and raises on a miss
                    print(f"{g.name}: close from {start:4.1f} deg -> touched at {res['jaw_deg']:+.3f} deg "
                          f"(expected {res['expected']:+.2f} +-0.2) OK", flush=True)
        if args.stage in ("sim", "move") and ok:
            for opening, shear in MOVES:
                for g in grips:
                    t = time.monotonic()
                    g.move_to(opening, shear, timeout_s=20)
                    jaw = g.measured_jaw()
                    print(f"{g.name}: target opening {opening:+.1f} shear {shear:+.1f} -> measured "
                          f"{jaw[0]:+.2f} / {jaw[1]:+.2f} deg in {time.monotonic() - t:.1f} s", flush=True)
    except Exception as e:
        ok = False
        print(f"STOPPED: {type(e).__name__}: {e}", flush=True)
    finally:
        for g in grips:
            try:
                g.shutdown()
            except Exception as e:
                print(f"{g.name} shutdown: {e}", flush=True)
            finally:
                g.close()
            print(f"{g.name}: state {g.state}, release {g.release_result}, fault "
                  f"{(g.fault_info or {}).get('reason')}", flush=True)
    print(f"\n{'PASSED' if ok else 'FAILED'} — logs in {run_dir}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
