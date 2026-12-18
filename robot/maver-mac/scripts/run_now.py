"""One supervised on-site attempt. No automatic retries, stop clearing or session takeover.

Specify the wired interface, measured table/cap heights, and on-site confirmations before starting.
The queued job covers the complete prepared trajectory. Use lab_check.py for
read-only checks.
"""
import argparse
from lab_check import inspect_setup, read_power
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from maver_mac.api import MaverClient, MaverError  # noqa: E402

PY = str(PROJECT / ".venv" / "bin" / "python")
MAVER = str(PROJECT / ".venv" / "bin" / "maver-mac")
SERVE_LOG = PROJECT / "runs" / "serve.log"
SESSION_FILE = PROJECT / "runs" / "current_session.json"


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def server_running():
    return subprocess.run(["pgrep", "-f", "replay_umi.py serve"], capture_output=True).returncode == 0


def ensure_server(trajectory):
    if server_running():
        sys.exit("An older replay server is running. Stop it before loading this audited recording.")
    if SESSION_FILE.exists():
        sys.exit("A session is active. Finish it first.")
    say("loading the replay server (once, ~40 s) …")
    SERVE_LOG.parent.mkdir(exist_ok=True)
    log = open(SERVE_LOG, "w")
    subprocess.Popen([PY, str(PROJECT / "scripts" / "replay_umi.py"), "serve",
                      str(trajectory),
                      "--confirm-onsite-ready", "--jaws-empty"], stdout=log, stderr=subprocess.STDOUT,
                     cwd=PROJECT, start_new_session=True)
    while "SERVER READY" not in SERVE_LOG.read_text(errors="replace"):
        if not server_running():
            sys.exit("replay server failed to load: see runs/serve.log")
        time.sleep(1)


def job_outcome(start_len, session):
    """Wait for this job's result in the server log: ('done'|'failed', text)."""
    while True:
        text = SERVE_LOG.read_text(errors="replace")[start_len:]
        for line in text.splitlines():
            if line.startswith("=== job done"):
                return "done", text
            if line.startswith("=== job FAILED"):
                return "failed", line
        if session.poll() is not None:
            return "failed", "Session ended before the job completed."
        if not server_running():
            return "failed", "replay server exited (see runs/serve.log)"
        time.sleep(.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--interface", required=True)
    parser.add_argument("--cap-height", type=float, required=True,
                        help="measured table top to cap target height, metres")
    parser.add_argument("--table-z", type=float, required=True,
                        help="measured table top height in robot base coordinates, metres")
    parser.add_argument("--confirm-onsite-ready", action="store_true", required=True)
    parser.add_argument("--jaws-empty", action="store_true", required=True)
    parser.add_argument("--prepared", type=Path, default=PROJECT / "runs/replay_filtered",
                        help="directory from a complete, passed preparation")
    parser.add_argument("keys", nargs="*", help="go.py key=value overrides")
    args = parser.parse_args()
    keys = ["hold_below=0.09", "mono_side_mm=80.0", "duration=64.73",
            f"cap_height={args.cap_height}", f"table_z={args.table_z}", *args.keys]
    decision = args.prepared / "decision.json"
    trajectory = (args.prepared / "trajectory.npz").resolve()
    if decision.exists():
        from maver_mac import source_filter
        try:
            source_filter.check_prepared_source(args.prepared)
        except (ValueError, OSError, KeyError) as error:
            sys.exit(str(error))
    if SESSION_FILE.exists() or any((PROJECT / "runs/replay_jobs").glob("*.json")):
        sys.exit("Active session or pending job. Inspect it before starting.")
    try:
        interface = inspect_setup(args.interface)
        if not decision.is_file() or not trajectory.is_file():
            sys.exit("No complete audited recording. Run offline preparation first.")
        from maver_mac import replay, source_filter
        traj = replay.Trajectory.load(trajectory)
        source_filter.require_filtered(traj, anchored=True)
        issues = source_filter.finger_issues(traj)
        if issues:
            sys.exit("Physical gripper replay refused: " + "; ".join(issues))
        ensure_server(trajectory)
        print("Real motion. Confirm supervision, physical E-stop in hand, clear workspace, "
              "empty jaws, verified calibration, robot charger disconnected and Mac on AC.")
        if input('Type "ready" to run once: ').strip() != "ready":
            sys.exit("Cancelled.")
        read_power(interface)  # require fresh telemetry after loading and the operator check
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
    if SESSION_FILE.exists() or any((PROJECT / "runs/replay_jobs").glob("*.json")):
        sys.exit("Unexpected session or job. Stopping.")
    start_len = len(SERVE_LOG.read_text(errors="replace"))
    with (PROJECT / "runs" / f"session_{time.strftime('%H%M%S')}.log").open("w") as log:
        sess = subprocess.Popen([MAVER, "robot", "api", "-i", interface, "--execute",
                                 "--confirm-onsite-ready", "--yes", "--no-window", "--port", "8771",
                                 "--duration", "1800"], stdout=log, stderr=subprocess.STDOUT, cwd=PROJECT)
        client = None
        try:
            # Queue only after our own session is running. A startup failure must leave no job behind.
            deadline = time.monotonic() + 120
            while not SESSION_FILE.exists():
                if sess.poll() is not None or time.monotonic() > deadline:
                    sys.exit(f"Session failed to start. See {log.name}")
                time.sleep(.2)
            meta = json.loads(SESSION_FILE.read_text())
            if meta["backend"] != "hardware" or meta["url"] != "http://127.0.0.1:8771" or sess.poll() is not None:
                sys.exit("Unexpected session. No job queued.")
            client = MaverClient()
            if client.wait_until_running()["backend"] != "hardware" or sess.poll() is not None:
                sys.exit("Unexpected session. No job queued.")
            subprocess.run([PY, str(PROJECT / "scripts/go.py"), *keys], check=True)
            result, text = job_outcome(start_len, sess)
            print(text)
        finally:
            if client is not None:
                try:
                    client.end_session()
                except MaverError:
                    pass
            try:
                sess.wait(timeout=30)
            except subprocess.TimeoutExpired:
                sess.terminate()
                sess.wait(timeout=15)
        if result != "done":
            sys.exit("Stopped. Inspect the fault before trying again.")


if __name__ == "__main__":
    main()
