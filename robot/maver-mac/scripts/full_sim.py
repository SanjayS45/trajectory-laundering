"""Replay a prepared recording with MuJoCo and two software UMI boards only."""
import json
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "runs"
SESSION = RUNS / "current_session.json"


def main():
    if SESSION.exists():
        sys.exit("A session file exists. End the other session before starting this simulation.")
    import replay_umi as umi
    from maver_mac import macos, replay
    from maver_mac.api import MaverClient
    trajectory = replay.Trajectory.load(RUNS / "replay_prepared" / "trajectory.npz")
    output = RUNS / time.strftime("full_sim_%Y%m%d_%H%M%S")
    output.mkdir(parents=True)
    print("Simulation only. Logs:", output, flush=True)
    macos.set_thread_qos(macos.QOS_CLASS_USER_INITIATED)
    macos.qos_for_new_threads(macos.QOS_CLASS_USER_INITIATED)
    boards = umi.build_grippers(umi.GRIPPER_BY_SIDE, output, sim=True)
    proc = client = None
    try:
        for g in boards.values():
            if g.sim_board is None:
                raise RuntimeError("Software gripper required")
            report = g.startup(jaws_empty=True)
            if report.get("problems"):
                raise RuntimeError(report["problems"])
            print(g.name, "software driver ready", flush=True)
        with (output / "simulator.log").open("w") as log:
            proc = subprocess.Popen([str(PROJECT / ".venv/bin/maver-mac"), "sim", "api",
                                     "--no-window", "--port", "8771", "--output", str(output / "plant"),
                                     "--duration", str(180 + float(trajectory.t_replay[-1]))],
                                    cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 120
        while not SESSION.exists() or SESSION.stat().st_size == 0:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("Simulation did not start. Check simulator.log")
            time.sleep(.2)
        info = json.loads(SESSION.read_text())
        if (info["backend"] != "simulation" or info["url"] != "http://127.0.0.1:8771"
                or Path(info["output"]).resolve() != (output / "plant").resolve()):
            raise RuntimeError("Refusing to attach to any other session")
        candidate = MaverClient()
        state = candidate.wait_until_running()
        if state["backend"] != "simulation" or candidate.url != info["url"] or proc.poll() is not None:
            raise RuntimeError("Expected our own simulation")
        client = candidate
        player = replay.Replayer(trajectory, client, boards, log_dir=output)
        player.plan_arms()
        summary = player.run()
        print(json.dumps(summary, indent=2), flush=True)
        if summary["status"] != "ok":
            raise RuntimeError(summary["reason"])
        with (output / "replay.jsonl").open() as rows:
            last = json.loads(next(line for line in reversed(rows.readlines()) if line.strip()))
        if last["k"] != len(trajectory.t_rec) - 1 or "tcp" not in last or len(last.get("grip", {})) != 2:
            raise RuntimeError("Missing final sample, arm feedback or gripper feedback")
        print("Both arms and both simulated grippers reached the final recording sample", last["k"], flush=True)
    finally:
        if client is not None:
            try:
                client.end_session()
            except Exception as exc:
                print("Session close:", exc)
        for g in boards.values():
            try:
                g.shutdown()
            finally:
                g.close()
        if proc is not None:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=15)
    final = json.loads((output / "plant/final.json").read_text())
    if final["backend"] != "simulation" or final["status"] != "ok" or final.get("fault"):
        raise RuntimeError(final)
    print("Simulation closed cleanly.")


if __name__ == "__main__":
    main()
