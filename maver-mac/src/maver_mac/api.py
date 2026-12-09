"""Python scripting API for a running maver-mac session (api mode).

Start a session first, e.g. ``maver-mac sim api``, then in another terminal:

    from maver_mac.api import MaverClient
    robot = MaverClient()                 # finds the running session automatically
    robot.wait_until_running()
    print(robot.tcp("left"))              # where the left hand is now
    robot.move_by("left", dz=0.05)        # raise the left hand 5 cm, wait until there
    robot.drive(vx=0.1, seconds=2)        # drive forward 0.1 m/s for 2 s, then stop
    robot.hold()

Everything is routed through hexfellow-deploy's controller, so its limits,
trajectory shaping and safety checks apply. Positions are metres in the robot
base frame (x forward, y left, z up); orientations are quaternions (x, y, z, w).
"""
import json
import math
import time
import urllib.error
import urllib.request

from .panel import SESSION_FILE


class MaverError(RuntimeError):
    pass


class MaverClient:
    def __init__(self, url=None, token=None):
        if url is None or token is None:
            if not SESSION_FILE.exists():
                raise MaverError("No running maver-mac session found. Start one with `maver-mac sim api`.")
            info = json.loads(SESSION_FILE.read_text())
            url, token = url or info["url"], token or info["token"]
        self.url, self.token = url.rstrip("/"), token

    # ------------------------------------------------------------- transport
    def _call(self, path, body=None, timeout=5.):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data=data, method="GET" if body is None else "POST",
                                         headers={"Content-Type": "application/json", "X-Maver-Token": self.token})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            try:
                detail = json.loads(error.read()).get("error")
            except ValueError:
                detail = str(error)
            raise MaverError(detail) from None
        except urllib.error.URLError as error:
            raise MaverError(f"session not reachable: {error.reason}") from None

    # ------------------------------------------------------------- reading
    def state(self):
        return self._call("/api/state")

    def tcp(self, side=None):
        poses = self.state()["tcp"]
        if poses is None:
            raise MaverError("hand poses not available yet")
        return poses if side is None else poses[side]

    def wait_until_running(self, timeout_s=120.):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            s = self.state()
            if s.get("fault"):
                raise MaverError(f"session fault: {s['fault']}")
            if s.get("phase") == "running" and s.get("tcp"):
                return s
            time.sleep(.2)
        raise MaverError("session did not start in time")

    # ------------------------------------------------------------- arms
    def hold(self):
        """Stop all motion (constrained braking) and keep the current pose."""
        return self._call("/api/hold", {})

    def move_to(self, left=None, right=None, wait=True, tolerance_m=0.01, timeout_s=30.):
        """Move hands to poses. Each pose: {"position_m": [x,y,z], "quaternion_xyzw": [...] (optional)}.

        A hand you leave out keeps its current pose.
        """
        body = {k: v for k, v in (("left", left), ("right", right)) if v is not None}
        if not body:
            raise ValueError("give a target for left and/or right")
        self._call("/api/target", body)
        if not wait:
            return self.tcp()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            s = self.state()
            if s.get("fault"):
                raise MaverError(f"session fault: {s['fault']}")
            errors = [math.dist(s["tcp"][side]["position_m"], pose["position_m"]) for side, pose in body.items()]
            if max(errors) <= tolerance_m:
                return s["tcp"]
            time.sleep(.05)
        raise MaverError(f"target not reached within {timeout_s} s (remaining error {max(errors):.3f} m). "
                         "It may be out of reach; the controller keeps the closest safe pose.")

    def move_by(self, side, dx=0., dy=0., dz=0., **kwargs):
        """Move one hand by an offset in metres (base frame), keeping its orientation."""
        current = self.tcp(side)
        target = dict(position_m=[p + d for p, d in zip(current["position_m"], (dx, dy, dz))],
                      quaternion_xyzw=current["quaternion_xyzw"])
        return self.move_to(**{side: target}, **kwargs)

    def run_waypoints(self, waypoints, pause_s=0.5, **kwargs):
        """Visit a list of {"left": pose, "right": pose} dicts in order (record/replay)."""
        for point in waypoints:
            self.move_to(left=point.get("left"), right=point.get("right"), **kwargs)
            time.sleep(pause_s)

    def record_waypoint(self):
        """Current hand poses, ready to store in a waypoint list (json-serialisable)."""
        return self.tcp()

    # ------------------------------------------------------------- base
    def drive(self, vx=0., vy=0., wz=0., seconds=1.):
        """Drive the base (m/s forward, m/s left, rad/s counter-clockwise) for some seconds, then stop.

        The command is a 0.2 s lease renewed every 80 ms: if this script stops or
        crashes, the base stops by itself.
        """
        end = time.monotonic() + seconds
        try:
            while time.monotonic() < end:
                self._call("/api/base", {"vx": vx, "vy": vy, "wz": wz}, timeout=1.)
                time.sleep(.08)
        finally:
            self.hold()

    # ------------------------------------------------------------- session
    def end_session(self):
        return self._call("/api/stop", {})
