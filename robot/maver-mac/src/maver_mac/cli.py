"""maver-mac command line.

  maver-mac sim drag                  simulator, drag the hands with the mouse
  maver-mac sim api                   simulator, web panel + Python API (drive, scripted moves)
  maver-mac preflight -i en5          check the Mac, cable and robot before a real session
  maver-mac monitor   -i en5          read-only live view of the real robot (cannot move it)
  maver-mac robot drag -i en5 --execute --confirm-onsite-ready
  maver-mac robot api  -i en5 --execute --confirm-onsite-ready [--lift 0.30]
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from . import DEPLOY_ROOT, PROJECT_ROOT, compat, macos

CHECKLIST = """
REAL ROBOT SESSION ({mode} mode) — safety checklist
  [ ] Your supervisor is present (required for the first sessions).
  [ ] Someone has a hand on the robot's PHYSICAL E-STOP.
  [ ] The space around the robot (arm reach + base path) is clear of people and objects.
  [ ] `maver-mac preflight` passed a moment ago.
  [ ] The Mac is on its charger and will stay awake (maver-mac keeps it awake while running).
Software HOLD / Q / closing the window brake the robot, but they are NOT an emergency stop.
"""


def _run_dir(kind):
    path = PROJECT_ROOT / "runs" / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}"
    return path


def _ensure_mjpython(argv):
    """macOS only lets the main thread open the MuJoCo window, which needs mjpython."""
    if os.environ.get("MAVER_MAC_MJPYTHON") == "1":
        return
    mjpython = Path(sys.prefix) / "bin" / "mjpython"
    if not mjpython.exists():
        raise SystemExit("mjpython not found in this environment; install mujoco (see README).")
    os.environ["MAVER_MAC_MJPYTHON"] = "1"
    # mjpython loads libpython by @rpath; uv-installed Pythons keep it outside the venv.
    import sysconfig
    libdir = sysconfig.get_config_var("LIBDIR")
    if libdir:
        os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(
            p for p in (libdir, os.environ.get("DYLD_FALLBACK_LIBRARY_PATH")) if p)
    os.execv(str(mjpython), [str(mjpython), "-m", "maver_mac.cli", *argv])


def _set_child_python():
    import multiprocessing as mp
    from .session import SPAWN
    python = Path(sys.prefix) / "bin" / "python"
    SPAWN.set_executable(str(python))
    mp.set_executable(str(python))


def preflight(interface, deployment_config, output):
    """Checks that open no robot session. Returns (passed, report)."""
    compat.apply()
    os.environ["HEXFELLOW_NET_INTERFACE"] = interface
    checks = []

    def check(name, ok, detail):
        checks.append(dict(check=name, passed=bool(ok), detail=detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    print("maver-mac preflight (opens no robot session, sends no commands)")
    check("power", *macos.check_power())
    ok, detail = macos.check_link(interface)
    check("ethernet link", ok, detail)
    try:
        import yaml
        network = yaml.safe_load((DEPLOY_ROOT / deployment_config).read_text())["robot"]["network"]
        for key in ("arm_controller_ip", "theta_controller_ip", "base_controller_ip"):
            check(f"ping {key.split('_')[0]} controller", *macos.ping6(network[key], interface))
    except Exception as error:
        check("robot addresses", False, f"{type(error).__name__}: {error}")
    try:
        import hex_device
        check("robot SDK version", hex_device.__version__ == "1.4.10", f"hex_device {hex_device.__version__} (needs 1.4.10)")
    except ImportError as error:
        check("robot SDK version", False, str(error))
    try:
        from omegaconf import OmegaConf
        from hexfellow_deploy.cli import validate_hardware_configuration
        # Same inputs as deploy's own --preflight: its runtime config plus the deployment.
        config = OmegaConf.load(DEPLOY_ROOT / "configs/simulation.yaml")
        config.workspace = str(DEPLOY_ROOT)
        config.deployment_config = deployment_config
        metadata = validate_hardware_configuration(config)
        check("deploy hardware configuration + research binding", True,
              f"profile {metadata['profile']} at {1 / metadata['actuation_limits']['dt_s']:g} Hz")
    except Exception as error:
        check("deploy hardware configuration + research binding", False, f"{type(error).__name__}: {error}")
    passed = all(c["passed"] for c in checks)
    report = dict(passed=passed, devices_opened=False, interface=interface,
                  deployment_config=deployment_config, checks=checks)
    output.mkdir(parents=True, exist_ok=True)
    (output / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\npreflight {'PASSED' if passed else 'FAILED'} — report: {output / 'preflight.json'}")
    return passed, report


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="maver-mac", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def session_args(p):
        p.add_argument("mode", choices=["drag", "api"], help="drag: mouse IK window; api: web panel + Python API")
        p.add_argument("--no-window", action="store_true", help="api mode without the 3D window")
        p.add_argument("--lift", type=float, default=None, metavar="METRES",
                       help="api mode: move the lift to this height (0.002-0.400 m) at startup, then lock it")
        p.add_argument("--base-speed", type=float, default=0.2, help="base speed cap, m/s (max 0.4)")
        p.add_argument("--base-yaw-rate", type=float, default=0.2, help="base turn-rate cap, rad/s (max 0.25)")
        p.add_argument("--port", type=int, default=8770, help="control panel port")
        p.add_argument("--duration", type=float, default=None, help="end automatically after this many seconds")
        p.add_argument("--output", type=Path, default=None, help="run folder (default runs/<kind>_<time>)")

    sim = sub.add_parser("sim", help="run in the MuJoCo simulator (safe, no robot)")
    session_args(sim)
    sim.add_argument("--scene", default=None, help="deploy scene YAML, e.g. configs/scenes/cube_on_table.yaml")

    robot = sub.add_parser("robot", help="control the REAL robot")
    session_args(robot)
    robot.add_argument("-i", "--interface", required=True, help="Mac Ethernet device, e.g. en5")
    robot.add_argument("--execute", action="store_true")
    robot.add_argument("--confirm-onsite-ready", action="store_true")
    robot.add_argument("--yes", action="store_true", help="skip the typed checklist confirmation")
    robot.add_argument("--deployment-config", default=None)

    pre = sub.add_parser("preflight", help="check Mac, cable, robot reachability and configuration")
    pre.add_argument("-i", "--interface", required=True)
    pre.add_argument("--deployment-config", default=None)

    mon = sub.add_parser("monitor", help="read-only live view of the real robot")
    mon.add_argument("-i", "--interface", required=True)
    mon.add_argument("--seconds", type=float, default=None)
    mon.add_argument("--output", type=Path, help="directory for the read-only JSONL telemetry")

    args = parser.parse_args(argv)
    from .session import LAB_ROBOT_CONFIG, Session, SessionOptions

    if args.command == "preflight":
        passed, _ = preflight(args.interface, args.deployment_config or LAB_ROBOT_CONFIG, _run_dir("preflight"))
        raise SystemExit(0 if passed else 2)
    if args.command == "monitor":
        from . import monitor
        monitor.run(args.interface, args.seconds, args.output or _run_dir("monitor"))
        return

    hardware = args.command == "robot"
    if hardware:
        if not (args.execute and args.confirm_onsite_ready):
            parser.error("the real robot needs both --execute and --confirm-onsite-ready")
        os.environ["HEXFELLOW_NET_INTERFACE"] = args.interface
    window = not args.no_window
    if args.mode == "drag" and not window:
        parser.error("drag mode needs the 3D window")
    if window:
        _ensure_mjpython(argv)
    _set_child_python()
    compat.apply()
    caffeinate = macos.prevent_sleep()
    if hardware:
        config = args.deployment_config or LAB_ROBOT_CONFIG
        passed, _ = preflight(args.interface, config, _run_dir("preflight"))
        if not passed:
            raise SystemExit("Preflight failed: fix the FAIL items above before using the real robot.")
        print(CHECKLIST.format(mode=args.mode))
        if not args.yes and input('Type "ready" when every item is true: ').strip().lower() != "ready":
            raise SystemExit("Not confirmed; nothing was started.")
    options = SessionOptions(
        backend="hardware" if hardware else "simulation", mode=args.mode,
        output=args.output or _run_dir(f"{args.command}_{args.mode}"),
        deployment_config=getattr(args, "deployment_config", None),
        scene=getattr(args, "scene", None), lift_height_m=args.lift, viewer=window,
        panel_port=args.port, base_speed_m_s=args.base_speed, base_yaw_rate_rad_s=args.base_yaw_rate,
        duration_s=args.duration)
    print(f"Starting {'REAL ROBOT' if hardware else 'simulation'} session ({args.mode} mode); "
          f"logs: {options.output}", flush=True)
    try:
        report = Session(options).run()
    finally:
        if caffeinate is not None:
            caffeinate.terminate()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
