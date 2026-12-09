"""Read-only robot monitor: connect, show live telemetry, never send a command.

Uses hexfellow-deploy's ``HexWholeBodyEndpoint(read_only=True)``. In that mode
deploy wraps the SDK so that every downstream control message (start, brake,
motor commands, ...) raises an error before it reaches the network; only
"set report frequency" and "enable KCP" (connection setup) may be sent. No
control session is requested, so the robot cannot move because of this tool.
"""
import json
import math
import os
from pathlib import Path
import time

from . import DEPLOY_ROOT, compat
from .session import LAB_ROBOT_CONFIG


def _fmt(value, digits=3):
    return "–" if value is None or (isinstance(value, float) and not math.isfinite(value)) else f"{value:.{digits}f}"


def summarize(endpoint):
    from hexfellow_deploy.hardware.umi_device import sensor_packet
    from hexfellow_deploy.robot.joints import LIFT, LEFT, RIGHT
    row = dict(t=time.monotonic(), devices={})
    for name, tap in endpoint.taps.items():
        try:
            value = tap.read()
            row["devices"][name] = {k: value.get(k) for k in (
                "received", "parking_stop", "state", "session_holder", "mine", "initialized",
                "calibrated", "battery", "warning", "motor_states", "odom", "range")
                if k in value}
            row["devices"][name]["age_ms"] = 1000 * (time.monotonic() - value["received"])
        except Exception as error:
            row["devices"][name] = dict(error=str(error))
    try:
        packet = sensor_packet(endpoint.state(), {}, {})
        row["lift_m"] = packet["joint_positions"][LIFT]
        row["left_rad"] = [packet["joint_positions"][n] for n in LEFT]
        row["right_rad"] = [packet["joint_positions"][n] for n in RIGHT]
    except Exception as error:
        row["state_error"] = f"{type(error).__name__}: {error}"
    return row


def render(row):
    lines = ["maver-mac monitor (READ-ONLY: no commands are sent)", ""]
    if "state_error" in row:
        lines.append(f"robot state: unavailable ({row['state_error']})")
    else:
        lines.append(f"lift height : {_fmt(row['lift_m'])} m")
        lines.append("left arm    : " + "  ".join(_fmt(q) for q in row["left_rad"]) + "  rad")
        lines.append("right arm   : " + "  ".join(_fmt(q) for q in row["right_rad"]) + "  rad")
    lines.append("")
    for name, d in row["devices"].items():
        if "error" in d:
            lines.append(f"{name:6s}: {d['error']}")
            continue
        parts = [f"age {_fmt(d.get('age_ms'), 0)} ms"]
        if d.get("parking_stop"):
            parts.append(f"PARKING STOP: {d['parking_stop']}")
        if "session_holder" in d:
            parts.append(f"session holder {d['session_holder']}" + (" (free)" if d['session_holder'] == 0 else ""))
        if "state" in d:
            parts.append(f"state {d['state']}")
        if d.get("battery"):
            parts.append(f"battery {d['battery']}")
        if d.get("warning"):
            parts.append(f"warning {d['warning']}")
        lines.append(f"{name:6s}: " + " | ".join(str(p) for p in parts))
    return "\n".join(lines)


def run(interface, seconds=None, output=None, deployment_config=LAB_ROBOT_CONFIG):
    compat.apply()
    os.environ["HEXFELLOW_NET_INTERFACE"] = interface
    from hexfellow_deploy.actuation import deployment
    from hexfellow_deploy.robotics.hardware.hexfellow_endpoint import HexWholeBodyEndpoint
    # execute=False: mapping and limits only; no execution authorization is requested.
    _, mapping, _, _ = deployment(DEPLOY_ROOT, Path(deployment_config), execute=False)
    print(f"Connecting read-only to the robot through {interface} …", flush=True)
    endpoint = HexWholeBodyEndpoint(mapping, read_only=True)
    log = None
    if output is not None:
        Path(output).mkdir(parents=True, exist_ok=True)
        log = open(Path(output) / "monitor.jsonl", "w")
    started = time.monotonic()
    try:
        while seconds is None or time.monotonic() - started < seconds:
            row = summarize(endpoint)
            print("\033[2J\033[H" + render(row) + "\n\nCtrl-C to quit.", flush=True)
            if log:
                log.write(json.dumps(row, default=str) + "\n")
            time.sleep(.5)
    except KeyboardInterrupt:
        pass
    finally:
        endpoint.close()
        if log:
            log.close()
