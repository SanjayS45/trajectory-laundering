"""Local web control panel and scripting API (http://127.0.0.1:8770).

Every motion request goes through hexfellow-deploy's own request path, so the
same checks apply as in deploy:

* ``target``      -> ControlComponent -> executor.submit(): paired TCP targets,
                     rejected if the observation is old or the arms moved meanwhile;
* ``manual_base`` -> executor.manual_base(): a velocity *lease* that expires
                     after 0.2 s unless renewed (hold-to-drive / deadman);
* ``hold``        -> constrained braking to a stop.
* ``jog``         -> one hand, one step of at most 5 mm from the previous jog target (panel hold-to-move,
                     at most 0.05 m/s), sent as a ``target``; release sends ``hold``.

This server adds stricter base caps (default 0.2 m/s, 0.2 rad/s), binds to
localhost only, and requires a per-session token for anything that moves.
In drag mode the 3D window owns the request topic, so the panel is read-only
(plus "end session").
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import math
from pathlib import Path
import secrets
import threading
import time

from . import PACKAGE_ROOT, PROJECT_ROOT

BASE_LEASE_S = 0.2
# Arm jog (hold-to-move in the panel): each request moves one hand at most JOG_MAX_STEP_M from the previous jog
# target. The page sends one step every 0.1 s and waits for each answer, so 5 mm/step caps the hand at 0.05 m/s.
# A step continues from the previous jog target only if it came within JOG_CHAIN_S; otherwise (first press, after a
# HOLD, or a pause) it starts from the measured pose. If the arm lags the jog target by more than JOG_MAX_LAG_M
# (blocked, out of reach), the target stops advancing instead of running away from the arm.
JOG_MAX_STEP_M = 0.005
JOG_CHAIN_S = 0.5
JOG_MAX_LAG_M = 0.02
SESSION_FILE = PROJECT_ROOT / "runs" / "current_session.json"


class RequestError(Exception):
    pass


class PanelServer:
    def __init__(self, session, port=8770):
        self.session = session
        self.port = port
        self.token = secrets.token_urlsafe(18)
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._tracker = None
        self._tracker_failed = None
        self.last_base = None
        self._jog_target = None   # dict(side, pose, t): the last jog target, for chaining steps

    # ---------------------------------------------------------------- server
    def start(self):
        panel = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, code, payload, content_type="application/json"):
                body = payload if isinstance(payload, bytes) else json.dumps(payload, default=str).encode()
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    page = (PACKAGE_ROOT / "panel.html").read_text().replace("__TOKEN__", panel.token)
                    self._reply(200, page.encode(), "text/html; charset=utf-8")
                elif self.path == "/api/state":
                    self._reply(200, panel.state())
                else:
                    self._reply(404, {"error": "not found"})

            def do_POST(self):
                if self.headers.get("X-Maver-Token") != panel.token:
                    return self._reply(403, {"error": "missing or wrong session token"})
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                    result = panel.handle(self.path, body)
                    self._reply(200, result)
                except RequestError as error:
                    self._reply(409, {"error": str(error)})
                except (ValueError, KeyError, TypeError) as error:
                    self._reply(400, {"error": f"{type(error).__name__}: {error}"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="panel", daemon=True)
        self.thread.start()
        SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
        info = dict(url=f"http://127.0.0.1:{self.port}", token=self.token,
                    output=str(self.session.output), mode=self.session.options.mode,
                    backend=self.session.options.backend, started=time.time())
        SESSION_FILE.write_text(json.dumps(info, indent=2) + "\n")
        SESSION_FILE.chmod(0o600)
        print(f"Control panel: http://127.0.0.1:{self.port}/", flush=True)

    def stop(self):
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        finally:
            if SESSION_FILE.exists():
                try:
                    if json.loads(SESSION_FILE.read_text()).get("token") == self.token:
                        SESSION_FILE.unlink()
                except (OSError, ValueError):
                    pass

    # ---------------------------------------------------------------- state
    def _measured(self):
        row = self.session.topics["feedback"].get(timeout=.002)
        return None if row is None else row["measured"]

    def _tcp(self, measured):
        if measured is None or self._tracker_failed:
            return None
        if self._tracker is None:
            path = self.session.output / "backend_metadata.json"
            if not path.exists():
                return None
            try:
                from .display import PoseTracker
                self._tracker = PoseTracker(json.loads(path.read_text()), self.session.output / "pose_tracker")
            except Exception as error:  # display model unavailable: state still works
                self._tracker_failed = f"{type(error).__name__}: {error}"
                return None
        with self._lock:
            self._tracker.update(measured)
            return self._tracker.tcp_base_frame()

    def state(self):
        from hexfellow_deploy.robot.joints import JOINTS, LIFT
        s = self.session
        status = s.topics["status"].get(timeout=.002) or {}
        backend = s.topics["backend_status"].get(timeout=.002) or {}
        measured = self._measured()
        diagnostic = status.get("diagnostic") or {}
        return dict(
            backend=s.options.backend, mode=s.options.mode,
            phase="fault" if self._fault(status, backend) else status.get("phase"),
            backend_phase=backend.get("phase"), fault=self._fault(status, backend),
            request_id=status.get("request_id"), request_error=status.get("request_error"),
            control_mode=diagnostic.get("mode"), ticks=status.get("ticks"),
            timing=status.get("timing"), manual_tcp=status.get("manual_tcp"),
            stopping=s.stop_event.is_set(),
            age_s=None if measured is None else time.monotonic() - measured["timestamp_s"],
            lift_m=None if measured is None else measured["joint_positions"][LIFT],
            joints=None if measured is None else {n: measured["joint_positions"][n] for n in JOINTS},
            tcp=self._tcp(measured), tcp_error=self._tracker_failed,
            base_caps=dict(speed_m_s=s.options.base_speed_m_s, yaw_rate_rad_s=s.options.base_yaw_rate_rad_s),
            base_command=self.last_base if self.last_base and time.monotonic() < self.last_base["expires_s"] else None,
            components=s.health.get("components"))

    # ---------------------------------------------------------------- requests
    def send(self, operation, **fields):
        """Publish one request to the control process; returns its id."""
        with self._lock:
            request = dict(id=next(self._ids), operation=operation, created_s=time.monotonic(), **fields)
            if not self.session.topics["request"].put(request, timeout=.01):
                raise RequestError("request channel busy; try again")
            return request["id"]

    def _fault(self, status=None, backend=None):
        """Any fault: the controller's or backend's status (with or without a message) or the session supervisor's."""
        if status is None:
            status = self.session.topics["status"].get(timeout=.002) or {}
        if backend is None:
            backend = self.session.topics["backend_status"].get(timeout=.002) or {}
        for name, state in (("controller", status), ("backend", backend)):
            if state.get("fault"):
                return state["fault"]
            if state.get("phase") == "fault":
                return f"{name} phase is 'fault'"
        return self.session.health.get("fault")

    def _require_api_mode(self):
        if self.session.options.mode != "api":
            raise RequestError("this session is in drag mode: use the 3D window (start with `maver-mac ... api`)")
        status = self.session.topics["status"].get(timeout=.002) or {}
        fault = self._fault(status)
        if fault:
            raise RequestError(f"controller fault: {fault}")
        if status.get("phase") not in ("running", "waiting_for_acceptance", "waiting_for_feedback",
                                       "waiting_for_publication"):
            raise RequestError(f"controller not running yet (phase: {status.get('phase')})")

    def wait_result(self, request_id, timeout_s=1.):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            status = self.session.topics["status"].get(timeout=.002) or {}
            if (status.get("request_id") or 0) >= request_id:
                if status.get("request_error"):
                    raise RequestError(f"rejected by controller: {status['request_error']}")
                return dict(id=request_id, accepted=True)
            fault = self._fault(status)
            if fault:
                raise RequestError(f"controller fault: {fault}")
            time.sleep(.01)
        raise RequestError("controller did not confirm the request within 1 s")

    def handle(self, path, body):
        if path == "/api/stop":
            self.session.request_stop("panel/API stop")
            return dict(stopping=True)
        if path == "/api/hold":
            if self.session.options.mode == "drag":
                raise RequestError("in drag mode press Space or R in the 3D window to HOLD")
            self.last_base = None
            self._jog_target = None
            return self.wait_result(self.send("hold"))
        self._require_api_mode()
        if path == "/api/target":
            self._jog_target = None
            return self.wait_result(self.send("target", action=self._action(body), observed=self._observation()))
        if path == "/api/jog":
            return self._jog(body)
        if path == "/api/base":
            velocity = [float(body.get(k, 0.)) for k in ("vx", "vy", "wz")]
            o = self.session.options
            if not all(math.isfinite(v) for v in velocity):
                raise ValueError("velocity must be finite")
            if math.hypot(velocity[0], velocity[1]) > o.base_speed_m_s + 1e-9 or abs(velocity[2]) > o.base_yaw_rate_rad_s + 1e-9:
                raise ValueError(f"base velocity above this session's caps "
                                 f"({o.base_speed_m_s} m/s, {o.base_yaw_rate_rad_s} rad/s)")
            expires = time.monotonic() + BASE_LEASE_S
            request_id = self.send("manual_base", velocity_body=velocity, expires_s=expires)
            self.last_base = dict(velocity_body=velocity, expires_s=expires)
            return dict(id=request_id, lease_s=BASE_LEASE_S)
        raise KeyError(f"unknown endpoint {path}")

    def _jog(self, body):
        """One small step of one hand (panel hold-to-move). body: side, dx, dy, dz (metres, base frame)."""
        side = body.get("side")
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        delta = [float(body.get(k, 0.)) for k in ("dx", "dy", "dz")]
        if not all(math.isfinite(d) for d in delta):
            raise ValueError("step must be finite")
        if math.hypot(*delta) > JOG_MAX_STEP_M + 1e-9:
            raise ValueError(f"jog step above {JOG_MAX_STEP_M * 1000:.0f} mm")
        current = self._tcp(self._observation())
        if current is None:
            raise RequestError("current hand poses unavailable")
        now, last = time.monotonic(), self._jog_target
        if last and last["side"] == side and now - last["t"] <= JOG_CHAIN_S:
            start = last["pose"]
        else:
            start = dict(position_m=list(current[side]["position_m"]),
                         quaternion_xyzw=list(current[side]["quaternion_xyzw"]))
        lag = math.dist(start["position_m"], current[side]["position_m"])
        lagging = lag > JOG_MAX_LAG_M
        target = start if lagging else dict(position_m=[p + d for p, d in zip(start["position_m"], delta)],
                                            quaternion_xyzw=start["quaternion_xyzw"])
        result = self.wait_result(self.send("target", action=self._action({side: target}),
                                            observed=self._observation()))
        self._jog_target = dict(side=side, pose=target, t=time.monotonic())
        return dict(result, target=target["position_m"], lag_m=round(lag, 4), lagging=lagging)

    def _observation(self):
        measured = self._measured()
        if measured is None or time.monotonic() - measured["timestamp_s"] > .5:
            raise RequestError("no fresh robot feedback")
        return measured

    def _action(self, body):
        measured = self._observation()
        # maver-mac has no gripper control yet and sends gripper_open=0 ("closed") with every target.
        # deploy drops it only for hands whose gripper is 'absent'. If a GP80 is fitted and configured,
        # that 0 would close it on every move: refuse instead of commanding a gripper by accident.
        fitted = {side: state for side, state in (measured.get("gripper_state") or {}).items() if state != "absent"}
        # The simulator derives gripper_state from MuJoCo jaw encoders and can never report 'absent'; there is no
        # hardware gripper to close, so the guard applies to the real robot only.
        if fitted and self.session.options.backend != "simulation":
            raise RequestError(f"gripper reported on {sorted(fitted)} ({fitted}); maver-mac has no gripper "
                               "control yet, so arm targets are refused rather than closing it by accident")
        current = self._tcp(measured)
        if current is None:
            raise RequestError("current hand poses unavailable")
        action = {}
        for side in ("left", "right"):
            target = body.get(side) or current[side]
            action[side] = dict(position_m=[float(x) for x in target["position_m"]],
                                quaternion_xyzw=[float(x) for x in target.get(
                                    "quaternion_xyzw", current[side]["quaternion_xyzw"])],
                                gripper_open=0)  # grippers are not fitted (lab config: grippers null)
        from hexfellow_deploy.interfaces.contract import Action
        return Action.from_dict(action).to_dict()  # deploy's envelope/format validation
