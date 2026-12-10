"""macOS timing qualification: a headless simulator session with continuous motion.

    .venv/bin/python scripts/soak_sim.py --minutes 10

Moves both hands back and forth and drives the base in short bursts through the
public API for the whole duration, then reports control-loop timing.
"""
import argparse
import json
import threading
import time
import traceback
from pathlib import Path

from maver_mac import PROJECT_ROOT
from maver_mac.api import MaverClient, MaverError
from maver_mac.session import Session, SessionOptions
from maver_mac.timing import analyze


def exercise(session, stop_at, log):
    try:
        while session.panel is None:
            time.sleep(.1)
        for _ in range(100):  # the panel writes runs/current_session.json just after it starts
            try:
                robot = MaverClient()
                break
            except MaverError:
                time.sleep(.1)
        else:
            robot = MaverClient()
        robot.wait_until_running(timeout_s=180)
        start = robot.tcp()
        cycle = 0
        while time.monotonic() < stop_at and not session.stop_event.is_set():
            dz = 0.05 if cycle % 2 == 0 else 0.0
            for side in ("left", "right"):
                target = dict(start[side], position_m=[*start[side]["position_m"][:2], start[side]["position_m"][2] + dz])
                try:
                    robot.move_to(**{side: target}, timeout_s=20)
                except MaverError as error:
                    if "fault" in str(error):
                        raise
                    # deploy's IK held the arm safely (e.g. "tracking stalled"); log and go on.
                    log.setdefault("ik_holds", []).append(dict(cycle=cycle, side=side, error=str(error)[:200]))
                    robot.hold()
            if cycle % 3 == 0:
                robot.drive(vx=0.1, seconds=1.0)
            cycle += 1
        log["cycles"] = cycle
    except Exception:
        log["error"] = traceback.format_exc()
    finally:
        session.request_stop("soak finished")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or PROJECT_ROOT / "runs" / f"soak_{time.strftime('%Y%m%d_%H%M%S')}"
    session = Session(SessionOptions(backend="simulation", mode="api", output=output, viewer=False,
                                     duration_s=args.minutes * 60 + 240))
    log = {}
    stop_at = time.monotonic() + 60 + args.minutes * 60  # ~60 s start-up allowance
    threading.Thread(target=exercise, args=(session, stop_at, log), daemon=True).start()
    report = session.run()
    result = dict(report=report, exercise=log, timing=analyze(output))
    (output / "timing_report.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
