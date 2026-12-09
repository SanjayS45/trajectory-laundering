"""Open-loop replay of a recorded UMI session on the Maver X4 arms and the UMI grippers 003L/003R.

    # 1. Computer only: recording -> trajectory (10x slower) + report. Touches no hardware.
    .venv/bin/python scripts/replay_umi.py prepare ../UMI005_data/UMI005_first_3_files/20261121T223458Z

    # 2. Report for a part of it (recording seconds), optionally with the hand motion scaled down
    .venv/bin/python scripts/replay_umi.py report runs/replay_prep_<time>/trajectory.npz --start-at 10 --duration 6

    # 3. Replay. Arms need a running `maver-mac robot api -i en13 --execute --confirm-onsite-ready` session
    #    (started WITHOUT --lift) in another Terminal. Grippers are opened here (USB) and need --jaws-empty.
    .venv/bin/python scripts/replay_umi.py run <trajectory.npz> --arms-only --duration 6 --confirm-onsite-ready
    .venv/bin/python scripts/replay_umi.py run <trajectory.npz> --grippers-only --jaws-empty
    .venv/bin/python scripts/replay_umi.py run <trajectory.npz> --jaws-empty --confirm-onsite-ready

The arms start from wherever they are and copy each recorded hand's motion from there. Grippers first move slowly to
the first recorded opening, then follow the recording. At the end (or on Ctrl-C, or any fault) the arms HOLD, the
grippers open to their park position and turn torque off. The arm session keeps running: end it in its own Terminal.

Recorded left gripper -> left arm + 003L; recorded right gripper -> right arm + 003R.
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]          # maver-mac
ROOT = PROJECT.parent                                   # repository root
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(ROOT))

from maver_mac import macos  # noqa: E402

# Heavy preparation (numpy/scipy imports, loading, reports) runs at background QoS, on the Mac's slow cores, so it
# can't delay a running robot session: a busy Mac made the robot time out on 2026-12-08. The light streaming part
# is raised to "user initiated" in cmd_run, still below the session's own "user interactive" threads.
macos.set_thread_qos(macos.QOS_CLASS_BACKGROUND)

from maver_mac import replay  # noqa: E402

GRIPPER_BY_SIDE = {"left": "003L", "right": "003R"}     # user, 2026-12-07: 003L on the left arm, 003R on the right

CHECKLIST = """
REPLAY ON THE REAL ROBOT ({what}) — safety checklist
  [ ] Someone has a hand on the robot's PHYSICAL E-STOP (it also cuts the grippers' 12 V).
  [ ] Nobody within reach of the arms; nothing near the grippers or in the arms' path.
  [ ] The grippers' jaws are empty (no bottle, nothing to grasp).
  [ ] The Mac is on its charger.
Ctrl-C here stops the replay: arms HOLD, grippers open and go limp. It is NOT an emergency stop.
"""


def run_dir(kind):
    return PROJECT / "runs" / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}"


def print_report(rep):
    print(f"replay {rep['replay_s'] / 60:.1f} min for recording {rep['recording_s'][0]}..{rep['recording_s'][1]} s "
          f"(slowdown {rep['slowdown']}x, hand motion scale {rep['scale']})")
    for side, r in rep["sides"].items():
        t = r["hand_travel_from_start_m"]
        print(f"  {side:5s} hand: travel from start max {t['max']:.3f} m (x {t['x']}, y {t['y']}, z {t['z']}); "
              f"wrist turns up to {r['wrist_turn_from_start_deg_max']} deg")
        print(f"        speed p95 {r['hand_speed_m_s']['p95']} m/s, over {replay.ARM_LIMIT_M_S} m/s "
              f"{r['hand_speed_over_limit_pct']}% | wrist p95 {r['wrist_rate_deg_s']['p95']} deg/s, over "
              f"{round(replay.ARM_LIMIT_RAD_S * 57.2958, 1)} deg/s {r['wrist_rate_over_limit_pct']}%")
        print(f"        fingers p95 {r['finger_speed_deg_s']['p95']} deg/s, over {replay.FINGER_LIMIT_DEG_S} deg/s "
              f"{r['finger_speed_over_limit_pct']}% | opening {r['opening_deg']} deg, shear {r['shear_deg']} deg, "
              f"clamped: opening {r['opening_clamped_pct']}%, shear {r['shear_clamped_pct']}%")
        if r["tracking_gaps_filled"]:
            gaps = ", ".join(f"{a:.1f} s for {d:.2f} s" for a, d in r["tracking_gaps_filled"])
            print(f"        lost position tracking filled in at: {gaps}")


def cmd_prepare(args):
    out = Path(args.out) if args.out else run_dir("replay_prep")
    out.mkdir(parents=True, exist_ok=True)
    print(f"reading {args.session} …", flush=True)
    traj = replay.prepare(args.session, slowdown=args.slowdown, rate_hz=args.rate)
    traj.save(out / "trajectory.npz")
    rep = replay.report(traj)
    (out / "report.json").write_text(json.dumps(dict(meta=traj.meta, report=rep), indent=2))
    print_report(rep)
    print(f"\ntrajectory: {out / 'trajectory.npz'}")


def cmd_report(args):
    traj = replay.Trajectory.load(args.trajectory)
    print_report(replay.report(traj, args.start_at, args.duration, args.scale))


def build_grippers(names, log, sim=False):
    from umi_gripper_driver import config, driver, facts, port, sim_board
    state_dir = log / "gripper_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg = config.DriverConfig.load(None, state_dir=str(state_dir), contact_check_at_startup=True)
    world = sim_board.SimWorld() if sim else None
    out = {}
    for side, name in names.items():
        f = facts.by_name(name)
        if sim:
            board = sim_board.SimBoard(world, f, start_opening=15.0)
            factory = (lambda b=board: sim_board.SimTransport(b))
        else:
            path = port.find_port(f.uid)
            factory = (lambda p=path: port.TtyTransport(p))
        out[side] = driver.Gripper(f, cfg, factory, str(log / "grippers"), allow_torque=True)
    return out


def cmd_run(args):
    arms = not args.grippers_only
    grips = not args.arms_only
    if args.arms_only and args.grippers_only:
        sys.exit("--arms-only and --grippers-only together leave nothing to replay")
    if grips and not args.jaws_empty:
        sys.exit("the grippers turn their motors on: confirm the jaws are empty with --jaws-empty")
    if arms and not args.confirm_onsite_ready:
        sys.exit("the arms move: confirm with --confirm-onsite-ready (and keep a hand on the E-stop)")
    traj = replay.Trajectory.load(args.trajectory)
    rep = replay.report(traj, args.start_at, args.duration, args.scale)
    print_report(rep)
    client = None
    if arms:
        from maver_mac.api import MaverClient
        client = MaverClient()
    log = run_dir("replay")
    what = " + ".join(x for x, on in (("arms", arms), ("grippers 003L/003R", grips)) if on)
    player = replay.Replayer(traj, client, {}, start_at=args.start_at, duration=args.duration, scale=args.scale,
                             log_dir=log)
    if arms:
        player.plan_arms()
        for s in replay.SIDES:
            p0 = player.tcp0[s]["position_m"]
            p = player.targets[s][0]
            print(f"  {s:5s} arm starts at {[round(x, 3) for x in p0]} m; targets stay within "
                  f"x {p[:, 0].min():.3f}..{p[:, 0].max():.3f}, y {p[:, 1].min():.3f}..{p[:, 1].max():.3f}, "
                  f"z {p[:, 2].min():.3f}..{p[:, 2].max():.3f} m (robot base frame)")
    if not args.sim_grippers or arms:
        print(CHECKLIST.format(what=what))
        if not args.yes and input('Type "ready" when every item is true: ').strip().lower() != "ready":
            sys.exit("cancelled: nothing moved")
    macos.set_thread_qos(macos.QOS_CLASS_USER_INITIATED)        # streaming: prompt, still below the session
    macos.qos_for_new_threads(macos.QOS_CLASS_USER_INITIATED)   # gripper driver loops, replay streams
    grippers = {}
    try:
        if grips:
            grippers = build_grippers(GRIPPER_BY_SIDE, log, sim=args.sim_grippers)
            for side, g in grippers.items():
                print(f"{g.name} ({side}): startup — checks, torque on, slow close to contact, open", flush=True)
                rep_g = g.startup(jaws_empty=True)
                if rep_g.get("problems"):
                    raise RuntimeError(f"{g.name} startup problems: {rep_g['problems']}")
        player.grippers = grippers
        summary = player.run()
    finally:
        for g in grippers.values():
            try:
                g.shutdown()             # open to park, torque off (confirmed)
            except Exception as error:
                print(f"{g.name} shutdown: {error}", flush=True)
            finally:
                g.close()
    print(json.dumps(summary, indent=2))
    print(f"log: {log}")
    if arms:
        print("The arms are in HOLD and the arm session is still running: end it in its own Terminal (Ctrl-C / Q).")
    sys.exit(0 if summary["status"] == "ok" else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="recording -> trajectory.npz + report (computer only)")
    p.add_argument("session", help="session folder holding the chunk folders, e.g. .../20261121T223458Z")
    p.add_argument("--slowdown", type=float, default=10.)
    p.add_argument("--rate", type=float, default=50., help="replay samples per second (gripper stream rate)")
    p.add_argument("--out")
    for name in ("report", "run"):
        q = sub.add_parser(name)
        q.add_argument("trajectory")
        q.add_argument("--start-at", type=float, default=0., help="recording seconds from the start")
        q.add_argument("--duration", type=float, help="recording seconds to replay (default: to the end)")
        q.add_argument("--scale", type=float, default=1., help="hand motion scale, 0 < x <= 1")
    r = sub.choices["run"]
    r.add_argument("--arms-only", action="store_true")
    r.add_argument("--grippers-only", action="store_true")
    r.add_argument("--jaws-empty", action="store_true", help="a person confirms both gripper jaws are empty")
    r.add_argument("--confirm-onsite-ready", action="store_true")
    r.add_argument("--yes", action="store_true", help="skip the typed checklist")
    r.add_argument("--sim-grippers", action="store_true", help=argparse.SUPPRESS)   # driver's software boards
    args = parser.parse_args()
    if not 0 < getattr(args, "scale", 1.) <= 1:
        parser.error("--scale must be in (0, 1]")
    {"prepare": cmd_prepare, "report": cmd_report, "run": cmd_run}[args.command](args)


if __name__ == "__main__":
    main()
