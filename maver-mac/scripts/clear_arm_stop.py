"""Clear a *remotely clearable* parking/emergency stop on ONE X7 arm. Sends nothing else.

    .venv/bin/python scripts/clear_arm_stop.py -i YOUR_INTERFACE --side left

What it does:
  1. Connects to the arm controller and reads the current stop state.
  2. If (and only if) a stop is set and the robot marks it remotely clearable,
     sends the SDK's "clear parking stop" message.
  3. Reads the state again and disconnects.

It never takes control of the arm (no session, no motor or brake commands):
the SDK's start()/stop() (take/release API control) are disabled before connecting.
deploy itself never clears stops automatically; use this only when the supervisor
has decided to, with the physical E-stop within reach.
"""
import argparse
import sys
import time

import yaml

from maver_mac import DEPLOY_ROOT
from maver_mac.session import LAB_ROBOT_CONFIG

PORTS = {"right": 8439, "left": 9439}  # deploy's lab mapping (arm controller)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--interface", required=True)
    parser.add_argument("--side", choices=sorted(PORTS), required=True)
    args = parser.parse_args()

    import hex_device
    from hex_device import HexDeviceApi, public_api_types_pb2
    from hex_device.arm import Arm

    calls = []
    # The stock SDK loop auto-clears a communication-timeout stop and then calls
    # start() (takes control). Disable take/release control for this script.
    Arm.start = lambda self: calls.append("start (blocked)")
    Arm.stop = lambda self: calls.append("stop (blocked)")
    original_clear = Arm._construct_clear_parking_stop_message

    def counted_clear(self):
        calls.append("clear parking stop message built (sent by script or SDK loop)")
        return original_clear(self)
    Arm._construct_clear_parking_stop_message = counted_clear

    network = yaml.safe_load((DEPLOY_ROOT / LAB_ROBOT_CONFIG).read_text())["robot"]["network"]
    url = f"ws://[{network['arm_controller_ip']}%{args.interface}]:{PORTS[args.side]}"
    print(f"Connecting to {args.side} arm at {url}")
    hex_device.set_log_level("WARNING")
    api = HexDeviceApi(ws_url=url, control_hz=100, enable_kcp=True, local_port=0)
    empty = public_api_types_pb2.ParkingStopDetail()
    result = 1
    try:
        deadline = time.monotonic() + 10
        arm = None
        while arm is None or not arm.has_new_data():
            if time.monotonic() > deadline:
                print("No data from the arm within 10 s; nothing sent.")
                return 2
            arm = next((d for d in api.device_list if isinstance(d, Arm)), None)
            time.sleep(.05)
        before = arm.get_parking_stop_detail()
        print(f"Session holder: {arm.get_session_holder()} (0 = nobody)")
        if before == empty:
            print("No stop is set now. Nothing to clear.")
            return 0
        print(f"Stop before: {str(before).strip()}")
        if not before.is_remotely_clearable:
            print("This stop is NOT remotely clearable; nothing sent. Use the robot's own reset.")
            return 3
        arm.clear_parking_stop()
        print("Sent: clear parking stop")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            time.sleep(.2)
            if arm.get_parking_stop_detail() == empty:
                print("Stop after: cleared")
                result = 0
                break
        else:
            print(f"Stop after: still set: {str(arm.get_parking_stop_detail()).strip()}")
    finally:
        api.close()
        if calls:
            print("SDK calls seen:", ", ".join(calls))
    return result


if __name__ == "__main__":
    sys.exit(main())
