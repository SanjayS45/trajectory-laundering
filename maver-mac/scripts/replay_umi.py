"""Open-loop replay of a recorded UMI session on the Maver X4 arms and the UMI grippers 003L/003R.

    # 1. Computer only: recording -> trajectory (10x slower) + report. Touches no hardware.
    .venv/bin/python scripts/replay_umi.py prepare "/path/to/recording/session"

    # 2. Report for a part of it (recording seconds), optionally with the hand motion scaled down
    .venv/bin/python scripts/replay_umi.py report runs/replay_prep_<time>/trajectory.npz --start-at 10 --duration 6

    # 3. Replay. Arms need a running `maver-mac robot api -i YOUR_INTERFACE --execute --confirm-onsite-ready` session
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

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(ROOT))

from maver_mac import macos  # noqa: E402
from maver_mac.api import MaverClient, MaverError  # noqa: E402  (light: standard library only)


def session_running():
    """True if a maver-mac robot session answers right now (light check, no heavy imports)."""
    try:
        return MaverClient().state().get("phase") is not None
    except MaverError:
        return False


# STARTING this program loads numpy/scipy, and on 2026-12-08 that made a running robot session time out four times
# (`API communication timeout`, `Fixed lift brake lost ...`, `MIT publisher source lease expired`), while the same
# computation in an already-loaded program did not. So: refuse to load anything heavy while a session runs. Start
# `run` first; it loads everything, then waits for you to start the session.
if session_running():
    sys.exit("A maver-mac robot session is running. Starting this program would disturb it (heavy libraries load "
             "at start-up). End the session first, start this program, then start the session when it says so.")

# Heavy preparation runs at background QoS (slow cores); streaming is raised to "user initiated" in cmd_run.
macos.set_thread_qos(macos.QOS_CLASS_BACKGROUND)

from maver_mac import replay  # noqa: E402
import numpy as np  # noqa: E402
import umi_gripper_driver.driver, umi_gripper_driver.config, umi_gripper_driver.facts  # noqa: E402,F401
import umi_gripper_driver.port, umi_gripper_driver.sim_board, umi_gripper_driver.loadcells  # noqa: E402,F401  (everything loads before the session)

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
        print(f"        speed p95 {r['hand_speed_m_s']['p95']} m/s (max {r['hand_speed_m_s']['max']}), over the replay cap {replay.ARM_LIMIT_M_S} m/s "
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


GRIP_MAX_S = 120.0        # grip mode's longest single contact: the driver's own ceiling (config.validate)
GRIP_MARGIN_S = 10.0      # a slowed-down recorded hold must end this much before GRIP_MAX_S
ZERO_SETTLE_S = 2.0       # as umi_bridge: open, empty and still for 2 s or more, then zero the load cells


def build_grippers(names, log, sim=False, grip_force_n=None, sim_object=None):
    """Grippers by side. With `grip_force_n`, grip mode is on (squeeze limited to that mean tip force) and each gripper
    gets its load cells (spans from facts.py, zero taken after startup by `zero_load_cells`), as umi_bridge does.
    `sim_object`: software boards only, an object between the pads ({"jaw": deg, "n_per_deg": k})."""
    from umi_gripper_driver import config, driver, facts, loadcells, port, sim_board
    state_dir = log / "gripper_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    extra = {} if grip_force_n is None else dict(grip=True, grip_force_max_n=float(grip_force_n),
                                                 grip_max_s=GRIP_MAX_S)
    cfg = config.DriverConfig.load(None, state_dir=str(state_dir), contact_check_at_startup=True, **extra)
    world = sim_board.SimWorld() if sim else None
    out = {}
    boards = {}
    for side, name in names.items():
        f = facts.by_name(name)
        if sim:
            board = boards[side] = sim_board.SimBoard(world, f, start_opening=15.0)
            factory = (lambda b=board: sim_board.SimTransport(b))
        else:
            path = port.find_port(f.uid)
            factory = (lambda p=path: port.TtyTransport(p))
        g = out[side] = driver.Gripper(f, cfg, factory, str(log / "grippers"), allow_torque=True)
        if grip_force_n is not None:
            g.loadcells = loadcells.LoadCells(f.uid, str(state_dir)).attach(g)
            g.grip.force = g.loadcells.grip_force
        g.sim_board = boards.get(side)
    return out


def zero_load_cells(grippers):
    """After startup (jaws empty and open): wait still, zero each gripper's load cells (retried once), as umi_bridge.
    Raises if a gripper ends without a zero: grip mode would then never see contact."""
    time.sleep(ZERO_SETTLE_S)
    for g in grippers.values():
        lc = getattr(g, "loadcells", None)
        if lc is None:
            continue
        for _ in range(2):
            lc.zero_by_hand()
            t0 = time.monotonic()
            while lc.zero.mode and time.monotonic() - t0 < 4:
                time.sleep(.05)
            if lc.zero.message.startswith("Zeroed"):
                break
        print(f"{g.name}: load cells: {lc.zero.message}", flush=True)
        if not lc.calibrated or not lc.zero.message.startswith("Zeroed"):
            raise RuntimeError(f"{g.name}: no load-cell zero ({lc.zero.message}); grip mode needs one")


def check_holds(traj, start_at, duration, slowdown):
    """Grip mode faults after GRIP_MAX_S in one contact: refuse a run whose slowed-down holds come too close."""
    holds = traj.holds(start_at, duration)
    if holds is None:
        sys.exit("this trajectory has no recorded forces: prepare it again (replay_umi.py prepare ...) to use --grip")
    worst = 0.
    for side, spans in holds.items():
        for a, b, peak in spans:
            print(f"  recorded hold, {side:5s}: {a:5.1f}..{b:5.1f} s, peak {peak:.1f} N -> {(b - a) * slowdown:5.0f} s "
                  f"in the replay")
            worst = max(worst, (b - a) * slowdown)
    if worst > GRIP_MAX_S - GRIP_MARGIN_S:
        sys.exit(f"the longest hold lasts {worst:.0f} s in this replay; grip mode allows {GRIP_MAX_S:.0f} s per contact "
                 f"(with {GRIP_MARGIN_S:.0f} s margin). Prepare with a smaller --slowdown or replay a shorter part.")


def check_anchor(args, traj):
    """--cap: place the hands on a real bottle. Checks, before any session: the table guard and that deploy's own arm
    model reaches every target within its joint limits. Returns (Placement, RobotMount)."""
    from maver_mac import anchor
    if args.pad_z is None or args.table_z is None:
        sys.exit("--cap needs --pad-z (measured flange-to-pad distance minus 0.130 m) and --table-z (table top height)")
    if args.scale != 1.:
        sys.exit("--scale does not apply to an anchored replay (the hands go where the bottle is)")
    placement = anchor.Placement(cap_m=tuple(args.cap), hold_below_cap_m=args.hold_below, yaw_deg=args.yaw)
    mount = anchor.RobotMount(pad_z_m=args.pad_z)
    i0, i1 = traj.window(args.start_at, args.duration)
    targets, pads = anchor.anchored_targets(traj, placement, mount, i0, i1)
    problems = replay.check_table(pads, args.table_z) + replay.check_envelope(targets) + \
        replay.check_speeds(targets, traj.rate_hz)
    print(f"Anchored on the bottle: cap centre {list(args.cap)} m, left pads {args.hold_below:.2f} m below it, "
          f"scene turned {args.yaw:+.0f} deg, table top {args.table_z:.3f} m")
    for s in replay.SIDES:
        p = pads[s][1]
        print(f"  {s:5s} pads: lowest {p[:, 2].min():.3f} m ({(p[:, 2].min() - args.table_z) * 100:.1f} cm above the "
              f"table), x {p[:, 0].min():.2f}..{p[:, 0].max():.2f}, y {p[:, 1].min():.2f}..{p[:, 1].max():.2f} m")
    reacher = anchor.Reach()            # loaded now, before the session: reused for the start path later
    reach = reacher.check(targets, every=25)
    print("  The arms start from rest: straight up to the table top + "
          f"{replay.START_CLEAR_M:.2f} m, across, then down to the first pose (checked again once the session runs).")
    for s, r in reach.items():
        print(f"  {s:5s} reach (deploy's arm model): {r['checked'] - r['unreachable']}/{r['checked']} poses "
              f"reachable, worst miss {r['worst_m'] * 1000:.0f} mm / {r['worst_deg']:.1f} deg")
        if r["unreachable"]:
            problems.append(f"{s} arm can't reach {r['unreachable']} of {r['checked']} checked poses")
    if problems:
        sys.exit("refused, nothing moved: " + "; ".join(problems))
    return placement, mount, reacher


def check_start_path(player, reacher):
    """Once the session runs: deploy's arm model must reach the whole up-across-down start path (10 points a leg)."""
    joints = player.client.state().get("joints")
    if not joints:
        raise SystemExit("refused, nothing moved: the session does not report joint angles, so the start path can't "
                         "be checked from the arm's real posture")
    reacher.seed(joints)
    from scipy.spatial.transform import Rotation, Slerp
    wps = [{s: (np.asarray(player.tcp0[s]["position_m"]), np.asarray(player.tcp0[s]["quaternion_xyzw"]))
            for s in replay.SIDES}] + player.start_path()
    path = {}
    for s in replay.SIDES:
        P, Q = [], []
        for a, b in zip(wps, wps[1:]):
            f = np.linspace(0, 1, 10)
            P += list(a[s][0] + f[:, None] * (b[s][0] - a[s][0]))
            Q += list(Slerp([0, 1], Rotation.from_quat([a[s][1], b[s][1]]))(f).as_quat())
        path[s] = (np.array(P), np.array(Q))
    r = reacher.check(path, every=1)
    bad = {s: v["unreachable"] for s, v in r.items() if v["unreachable"]}
    if bad:
        raise SystemExit(f"refused, nothing moved: the start path is not reachable everywhere: {bad}")
    print("  start path (up, across, down) reachable: " + ", ".join(f"{s} {v['checked']}/{v['checked']}"
                                                                    for s, v in r.items()))


def wait_for_session():
    """After everything is loaded: wait until a robot session runs, without disturbing it (light requests only)."""
    print("\nEverything is loaded. Start the robot session in another Terminal using your Ethernet interface:\n"
          "  .venv/bin/maver-mac robot api -i YOUR_INTERFACE --execute --confirm-onsite-ready\n"
          "Waiting for it to run (Ctrl-C cancels; nothing moves until you confirm) …", flush=True)
    while True:
        try:
            client = MaverClient()
            state = client.state()
            if state.get("fault"):
                sys.exit(f"session fault: {state['fault']}; nothing moved")
            if state.get("phase") in replay.RUNNING_PHASES and state.get("tcp"):
                print("Robot session is running.", flush=True)
                return client
        except MaverError:
            pass
        time.sleep(1.)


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
    if args.grip is not None:
        if not grips:
            sys.exit("--grip needs the grippers")
        if not 0 < args.grip <= 10:
            sys.exit("--grip: the squeeze limit must be 0 < N <= 10 (the driver refuses more)")
        if args.sim_object is not None and not args.sim_grippers:
            sys.exit("--sim-object is for the software grippers only")
        print(f"Grip mode ON: squeeze limited to {args.grip:.1f} N mean tip force; a gripper fault opens both "
              f"grippers and DROPS what they hold.")
        check_holds(traj, args.start_at, args.duration, traj.meta.get("slowdown", 1.))
    anchor_spec, reacher = None, None
    if args.cap is not None:
        placement, mount, reacher = check_anchor(args, traj)
        anchor_spec = (placement, mount)
    client = wait_for_session() if arms else None
    log = Path(args.log_dir) if args.log_dir else run_dir("replay")
    what = " + ".join(x for x, on in (("arms", arms), ("grippers 003L/003R", grips)) if on)
    player = replay.Replayer(traj, client, {}, start_at=args.start_at, duration=args.duration, scale=args.scale,
                             log_dir=log, anchor=anchor_spec, table_z=args.table_z)
    if arms:
        player.plan_arms()
        if reacher is not None:
            check_start_path(player, reacher)
        for s in replay.SIDES:
            p0 = player.tcp0[s]["position_m"]
            p = player.targets[s][0]
            print(f"  {s:5s} arm starts at {[round(x, 3) for x in p0]} m; targets stay within "
                  f"x {p[:, 0].min():.3f}..{p[:, 0].max():.3f}, y {p[:, 1].min():.3f}..{p[:, 1].max():.3f}, "
                  f"z {p[:, 2].min():.3f}..{p[:, 2].max():.3f} m (robot base frame)")
    if not args.sim_grippers or arms:
        print(CHECKLIST.format(what=what))
        if args.start_file:
            print(f"Waiting for {args.start_file} to appear (the supervisor's go-ahead) …", flush=True)
            start = Path(args.start_file)
            while not start.exists():
                time.sleep(.2)
            start.unlink()
        elif not args.yes and input('Type "ready" when every item is true: ').strip().lower() != "ready":
            sys.exit("cancelled: nothing moved")
        if arms:
            player.plan_arms()     # again, right before moving: the arms may have been moved meanwhile
            if reacher is not None:
                check_start_path(player, reacher)
            state = client.state()
            if state.get("fault"):
                sys.exit(f"session fault: {state['fault']}; nothing moved")
    macos.set_thread_qos(macos.QOS_CLASS_USER_INITIATED)        # streaming: prompt, still below the session
    macos.qos_for_new_threads(macos.QOS_CLASS_USER_INITIATED)   # gripper driver loops, replay streams
    grippers = {}
    try:
        if grips:
            grippers = build_grippers(GRIPPER_BY_SIDE, log, sim=args.sim_grippers, grip_force_n=args.grip)
            for side, g in grippers.items():
                print(f"{g.name} ({side}): startup — checks, torque on, slow close to contact, open", flush=True)
                rep_g = g.startup(jaws_empty=True)
                if rep_g.get("problems"):
                    raise RuntimeError(f"{g.name} startup problems: {rep_g['problems']}")
            if args.grip is not None:
                zero_load_cells(grippers)
                if args.sim_object is not None:
                    for g in grippers.values():
                        g.sim_board.switches["object"] = dict(jaw=args.sim_object, n_per_deg=2.0)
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
    p.add_argument("session", help="recording session folder containing the chunk folders")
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
    r.add_argument("--start-file", help="instead of typing ready: start when this file appears (it is removed)")
    r.add_argument("--sim-grippers", action="store_true", help=argparse.SUPPRESS)   # driver's software boards
    r.add_argument("--grip", type=float, metavar="N",
                   help="grip mode: hold objects, squeeze limited to N newtons mean tip force (0 < N <= 10)")
    r.add_argument("--sim-object", type=float, help=argparse.SUPPRESS)  # software boards: object this jaw wide
    r.add_argument("--log-dir", help=argparse.SUPPRESS)                  # tests: where the run log goes
    r.add_argument("--cap", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="anchor on a real bottle: its cap centre in the robot base frame (m)")
    r.add_argument("--hold-below", type=float, default=.10, help="left pads hold this far below the cap centre (m)")
    r.add_argument("--yaw", type=float, default=0., help="turn the recorded scene about the vertical (deg)")
    r.add_argument("--pad-z", type=float, help="finger-pad centre along deploy's TCP z (m): flange-to-pad - 0.130")
    r.add_argument("--table-z", type=float, help="table top height in the robot base frame (m)")
    args = parser.parse_args()
    if not 0 < getattr(args, "scale", 1.) <= 1:
        parser.error("--scale must be in (0, 1]")
    {"prepare": cmd_prepare, "report": cmd_report, "run": cmd_run}[args.command](args)


if __name__ == "__main__":
    main()
