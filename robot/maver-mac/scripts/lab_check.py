"""Identify the Mac peripherals and, with a confirmed wired link, read telemetry only."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from maver_mac import macos
from umi_gripper_driver import facts, port

MAVER = str(ROOT / ".venv/bin/maver-mac")


def check_battery(row):
    base = row.get("devices", {}).get("base") or {}
    power = base.get("battery") or {}
    soc, voltage = power.get("thousandth"), power.get("voltage")
    age = base.get("age_ms")
    if not all(type(x) in (int, float) and math.isfinite(x) for x in (soc, voltage, age)):
        raise ValueError("Missing or invalid battery reading.")
    if not (0 <= age < 1000 and 0 <= soc <= 1000 and voltage > 0):
        raise ValueError("Stale or invalid battery reading.")
    if base.get("warning") is not None:
        raise ValueError("Robot base warning. Check the robot status.")
    if power.get("charging") is not False:
        raise ValueError("Cannot verify the robot charger is disconnected.")
    if soc < 200:
        raise ValueError(f"Robot has {soc / 10:.1f}% charge. Charge it to at least 20%.")
    return soc / 10


def read_power(interface):
    with tempfile.TemporaryDirectory() as out:
        result = subprocess.run([MAVER, "monitor", "-i", interface, "--seconds", "3", "--output", out],
                                capture_output=True, text=True, timeout=45)
        if result.returncode:
            raise ValueError("Read-only monitor failed. " + result.stderr.strip()[-300:])
        rows = (Path(out) / "monitor.jsonl").read_text().splitlines()
        if not rows:
            raise ValueError("No robot telemetry received.")
        row = json.loads(rows[-1])
        percent = check_battery(row)
        print(f"Robot battery {percent:.1f}%   Charger disconnected   Lift {row.get('lift_m')} m")
        return percent


def inspect_setup(interface=None):
    if (ROOT / "runs/current_session.json").exists():
        raise ValueError("A session file exists. Finish the active session before running checks.")
    problems = []
    def check(label, ok, detail):
        print(f"[{'OK' if ok else 'CHECK'}] {label}   {detail}", flush=True)
        if not ok:
            problems.append(label)
    check("Mac power", *macos.check_power())
    for name in ("003L", "003R"):
        try:
            device = port.find_port(facts.by_name(name).uid)
            check(name, True, device)
        except FileNotFoundError:
            check(name, False, "Check the wrist servo cable.")
    cameras = subprocess.run(["ioreg", "-p", "IOUSB", "-w", "0"], text=True, capture_output=True, timeout=10)
    check("ZED 2i", "ZED 2i@" in cameras.stdout, "Black webcam cable")
    links = {i: name for i,name in macos.wired_interfaces().items()
             if re.search(r"Ethernet|\bLAN\b|10/100|1000BASE|GbE|AX88179", name, re.I)}
    active = [i for i in links if macos.check_link(i)[0]]
    if interface is None and len(active) == 1:
        interface = active[0]
    check("Ethernet", interface in active, f"active wired ports {active}  adapters {list(links)}")
    if interface not in active:
        raise ValueError("Check the Ethernet adapter, blue cable and robot power. Select -i enN if needed.")
    subprocess.run([MAVER, "preflight", "-i", interface],check=True,timeout=90,cwd=ROOT)
    read_power(interface)
    if problems:
        raise ValueError("Unresolved checks: " + ", ".join(problems))
    return interface


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--interface")
    try:
        device = inspect_setup(parser.parse_args().interface)
        print(f"Device checks passed on {device}. No motion requested. Verify calibration and clearance separately.")
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
