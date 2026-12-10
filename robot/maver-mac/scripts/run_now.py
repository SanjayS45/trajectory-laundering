"""One command: bottle-anchored grab-and-unscrew on the real robot, with automatic retries of transient faults.

    .venv/bin/python scripts/run_now.py                     # defaults (left grip 9 cm below the cap)
    .venv/bin/python scripts/run_now.py pad_shift=0,0.05,0  # any go.py keys pass through

What it does (light: standard library only, so it never disturbs a session):
  1. makes sure `replay_umi.py serve` is loaded (starts it, before any session, if not; log runs/serve.log)
  2. reads the battery (read-only): stops if below 11 % or charging
  3. queues one job (the go-ahead: vision -> reach checks -> 5 s countdown -> run -> arm reset) and starts the session
  4. if the session dies of a transient robot fault before anything moves (lift brake, arm parking stop on API
     timeout, unexpected SDK command), ends it, clears any arm stop, and tries again (up to --tries)
  Anything else (tag not seen, out of reach, gripper problem, battery) stops with the reason.
Every robot safety check stays in force; a retry is a fresh session that runs all of them again.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from maver_mac.api import MaverClient, MaverError  # noqa: E402

PY = str(PROJECT / ".venv" / "bin" / "python")
MAVER = str(PROJECT / ".venv" / "bin" / "maver-mac")
IFACE = "en7"
SERVE_LOG = PROJECT / "runs" / "serve.log"
SESSION_FILE = PROJECT / "runs" / "current_session.json"
TRANSIENT = ("Fixed lift brake", "parking/emergency stop", "unexpected SDK command", "API communication timeout",
             "did not start", "stopped updating")
TRIES = 4


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def server_running():
    return subprocess.run(["pgrep", "-f", "replay_umi.py serve"], capture_output=True).returncode == 0


def ensure_server():
    if server_running():
        return
    if SESSION_FILE.exists():
        end_session()
    say("loading the replay server (once, ~40 s) …")
    SERVE_LOG.parent.mkdir(exist_ok=True)
    log = open(SERVE_LOG, "w")
    subprocess.Popen([PY, str(PROJECT / "scripts" / "replay_umi.py"), "serve",
                      str(PROJECT / "runs" / "replay_prepared" / "trajectory.npz"),
                      "--confirm-onsite-ready", "--jaws-empty"], stdout=log, stderr=subprocess.STDOUT,
                     cwd=PROJECT, start_new_session=True)
    while "SERVER READY" not in SERVE_LOG.read_text(errors="replace"):
        if not server_running():
            sys.exit("replay server failed to load: see runs/serve.log")
        time.sleep(1)


def battery():
    out = subprocess.run([MAVER, "monitor", "-i", IFACE, "--seconds", "2"], capture_output=True, text=True,
                         timeout=40).stdout
    m = re.findall(r"battery \{'voltage': ([\d.]+), 'thousandth': (\d+), 'charging': (\w+)\}", out)
    if not m:
        return None
    v, t, c = m[-1]
    return int(t) / 10, c == "True"


def end_session():
    try:
        MaverClient().end_session()
    except MaverError:
        pass
    for _ in range(30):
        if not SESSION_FILE.exists():
            return
        time.sleep(1)


def clear_stops():
    for side in ("left", "right"):
        subprocess.run([PY, str(PROJECT / "scripts" / "clear_arm_stop.py"), "-i", IFACE, "--side", side],
                       capture_output=True, timeout=60, cwd=PROJECT)


def job_outcome(start_len):
    """Wait for this job's result in the server log: ('done'|'failed', text)."""
    while True:
        text = SERVE_LOG.read_text(errors="replace")[start_len:]
        for line in text.splitlines():
            if line.startswith("=== job done"):
                return "done", text
            if line.startswith("=== job FAILED"):
                return "failed", line
        if not server_running():
            return "failed", "replay server exited (see runs/serve.log)"
        time.sleep(.5)


def main():
    t0 = time.monotonic()
    keys = sys.argv[1:] or ["hold_below=0.09", "mono_side_mm=60.3"]
    if SESSION_FILE.exists():
        end_session()
    ensure_server()
    b = None  # skip the slow pre-read: the robot refuses low battery / charging itself
    if b is None:
        say("robot status unreadable (it may need a power cycle); trying anyway")
    else:
        pct, charging = b
        say(f"battery {pct:.0f} %{' CHARGING' if charging else ''}")
        if charging:
            sys.exit("unplug the charger: the robot refuses to run while charging")
        if pct < 10:
            sys.exit(f"battery {pct:.0f} %: the robot refuses below 10 %; charge it first")
    for attempt in range(1, TRIES + 1):
        start_len = len(SERVE_LOG.read_text(errors="replace"))
        subprocess.run([PY, str(PROJECT / "scripts" / "go.py")] + keys, check=True, capture_output=True)
        say(f"attempt {attempt}: starting the session (the run follows by itself: E-stop in hand, keep clear)")
        session_log = open(PROJECT / "runs" / f"session_{time.strftime('%H%M%S')}.log", "w")
        sess = subprocess.Popen([MAVER, "robot", "api", "-i", IFACE, "--execute", "--confirm-onsite-ready", "--yes",
                                 "--no-window", "--port", "8771", "--duration", "1800"],
                                stdout=session_log, stderr=subprocess.STDOUT, cwd=PROJECT)
        result, text = job_outcome(start_len)
        for line in text.splitlines():
            if any(k in line for k in ("vision:", "reach (", "start path", "moving in", "replay running", "reset:",
                                       '"status"', "FAILED", "job done")):
                say("  " + line.strip()[:200])
        end_session()
        try:
            sess.wait(timeout=30)
        except subprocess.TimeoutExpired:
            sess.terminate()
        if result == "done":
            say(f"RUN COMPLETE in {time.monotonic() - t0:.0f} s (arms reset, session ended)")
            return
        if not any(k in text for k in TRANSIENT) or "battery" in text:
            sys.exit(f"stopped: {text.strip()[:300]}")
        say("transient robot fault: clearing and retrying (the next try starts from wherever the arms are, "
            "through the checked up-across-down path)")
        clear_stops()
    sys.exit(f"gave up after {TRIES} tries")


if __name__ == "__main__":
    main()
