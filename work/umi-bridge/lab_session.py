"""Drive an existing Zi control owner and an already-started Raj gripper pair."""
import time

from bridge import Plan, ReplayBridge


class ZiRequests:
    """Zi's normal control mailbox. Wait for acceptance before delivering that jaw target."""
    def __init__(self, request, status):
        self.request = request
        self.status = status
        self.hold_id = -2  # Zi's supervisor reserves -1 for final_hold

    def receive(self, message, measured, now):
        deadline = now + .08  # inside the arm and gripper leases
        if not self.request.put(message, timeout=.002):
            raise RuntimeError("Zi's control request mailbox is unavailable")
        while time.monotonic() < deadline:
            state = self.status.get(timeout=.002)
            if state and state.get("phase") == "fault":
                raise RuntimeError(f"Zi's controller faulted: {state.get('fault')}")
            if state and state.get("request_id") == message["id"]:
                age = time.monotonic() - state["published_s"]
                if not 0 <= age < .1 or not state.get("manual_tcp", {}).get("enabled") or state.get("request_error"):
                    raise RuntimeError(f"Zi's controller refused the replay: {state.get('request_error')}")
                return
            time.sleep(.001)
        raise TimeoutError("No timely arm-controller acknowledgement")

    def stop(self, measured, reason):
        if not self.request.put(dict(id=self.hold_id, operation="hold", created_s=time.monotonic()), timeout=.005):
            raise RuntimeError("Arm HOLD could not be delivered; the last target lease expires after 0.1 s")
        deadline = time.monotonic() + .1
        while time.monotonic() < deadline:
            state = self.status.get(timeout=.002) or {}
            if state.get("request_id") == self.hold_id and not state.get("request_error") and not state.get("manual_tcp", {}).get("enabled", True):
                self.hold_id -= 1
                return
            time.sleep(.002)
        raise TimeoutError("Zi did not acknowledge HOLD before the arm target lease expired")


def play_on_session(run, topics, grippers, driver_safety, kinematics, *, stopping):
    """Call from a replay-only Zi session with operator ownership and calibrated, already-armed grippers.

    topics: request, status and feedback wrappers from Zi's registry. kinematics: a separate
    hexfellow_deploy.robot.kinematics.Kinematics for that session's actual URDF and assembly.
    stopping: the owner's stop callback. The caller retains driver and supervisor lifetime.
    """
    plan = Plan.load(run)
    plan.require_lab_run()  # before any enable or target reaches either driver
    port = ZiRequests(topics["request"], topics["status"])
    bridge = ReplayBridge(plan, kinematics, port, grippers, driver_safety)
    bridge.prepare()
    state = topics["status"].get(timeout=.003) or {}
    age = time.monotonic() - state.get("published_s", float("-inf"))
    if not 0 <= age < .1 or state.get("phase") != "running" or state.get("fault") or state.get("manual_tcp", {}).get("enabled"):
        raise RuntimeError("A fresh, idle arm control session is required")
    bridge.sequence = max(0, state.get("request_id") or 0)
    measured = None
    try:
        while not stopping():
            sample = topics["feedback"].get(timeout=.003)
            if not sample:
                raise RuntimeError("No measured arm feedback")
            measured = sample["measured"]
            if not bridge.active:
                bridge.begin(measured)
                continue  # refresh both clocks after enable acknowledgement
            elapsed, _, _ = bridge.step(measured)
            if elapsed >= plan.time[-1]:
                bridge.stop(measured)
                return
        raise InterruptedError("Robot session requested stop")
    except BaseException:
        if bridge.active:
            bridge.stop(measured, fault=True)
        raise


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Check a saved trajectory for lab registration and motion-review coverage")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        Plan.load(args.run).require_lab_run()
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Lab file check stopped: {error}\n")
    print("Lab trajectory files passed. Board limits, mount, live feedback and start pose are checked at session entry.")
