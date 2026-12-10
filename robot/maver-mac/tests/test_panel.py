"""Panel / scripting API rules, tested without processes or a robot."""
import json
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

from maver_mac import topics
from maver_mac.panel import PanelServer, BASE_LEASE_S
from hexfellow_deploy.robot.joints import JOINTS


class FakeSession:
    def __init__(self, tmp_path, mode="api", phase="running"):
        self.options = SimpleNamespace(mode=mode, backend="simulation", base_speed_m_s=0.2,
                                       base_yaw_rate_rad_s=0.2, panel_port=0)
        self.output = tmp_path
        self.health = dict(fault=None, components={})
        self.stop_event = threading.Event()
        self.stop_reason = None
        self.topics = {name: topics.make("hexfellow_deploy.topics.JsonTopic", name)
                       for name in ("request", "status", "backend_status")}
        self.topics["feedback"] = topics.make("hexfellow_deploy.control_topics.FeedbackTopic", "feedback")
        self.topics["status"].put(dict(phase=phase, request_id=None))
        now = time.monotonic()
        measured = dict(timestamp_s=now, joint_positions={n: 0.0 for n in JOINTS},
                        joint_velocities={n: 0.0 for n in JOINTS},
                        gripper_state={"left": "absent", "right": "absent"})
        self.topics["feedback"].put(dict(measured=measured, received={g: now for g in ("left", "right", "theta", "base")},
                                         publication_sequence=1, published_s=now))

    def request_stop(self, reason):
        self.stop_reason = reason
        self.stop_event.set()

    def close(self):
        for t in self.topics.values():
            t.clean_up()


@pytest.fixture
def panel_factory(tmp_path, monkeypatch):
    import maver_mac.panel as panel_module
    monkeypatch.setattr(panel_module, "SESSION_FILE", tmp_path / "current_session.json")
    made = []

    def make(mode="api", phase="running"):
        session = FakeSession(tmp_path, mode, phase)
        panel = PanelServer(session, port=0)
        panel.start()
        panel.url = f"http://127.0.0.1:{panel.httpd.server_address[1]}"
        made.append((session, panel))
        return session, panel
    yield make
    for session, panel in made:
        panel.stop()
        session.close()


def post(panel, path, body=None, token=True):
    request = urllib.request.Request(panel.url + path, data=json.dumps(body or {}).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              **({"X-Maver-Token": panel.token} if token else {})})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_motion_requires_session_token(panel_factory):
    session, panel = panel_factory()
    code, body = post(panel, "/api/base", {"vx": 0.1}, token=False)
    assert code == 403
    assert session.topics["request"].get() is None


def test_base_command_is_a_short_lease_within_caps(panel_factory):
    session, panel = panel_factory()
    code, body = post(panel, "/api/base", {"vx": 0.1, "wz": 0.1})
    assert code == 200 and body["lease_s"] == BASE_LEASE_S
    request = session.topics["request"].get()
    assert request["operation"] == "manual_base"
    assert request["velocity_body"] == [0.1, 0.0, 0.1]
    assert 0 < request["expires_s"] - time.monotonic() <= BASE_LEASE_S  # expires on its own


def test_base_caps_are_enforced(panel_factory):
    session, panel = panel_factory()
    for body in ({"vx": 0.3}, {"vx": 0.15, "vy": 0.15}, {"wz": 0.25}, {"vx": float("nan")}):
        code, _ = post(panel, "/api/base", body)
        assert code == 400, body
    assert session.topics["request"].get() is None


def test_drag_mode_panel_cannot_command_motion(panel_factory):
    session, panel = panel_factory(mode="drag")
    for path, body in (("/api/base", {"vx": 0.1}), ("/api/hold", {}),
                       ("/api/target", {"left": {"position_m": [0.3, 0.2, 0.8]}})):
        code, _ = post(panel, path, body)
        assert code == 409, path
    assert session.topics["request"].get() is None
    code, _ = post(panel, "/api/stop")
    assert code == 200 and session.stop_event.is_set()


def test_requests_refused_on_controller_fault(panel_factory):
    session, panel = panel_factory()
    session.topics["status"].put(dict(phase="fault", fault="RuntimeError: test"))
    code, body = post(panel, "/api/base", {"vx": 0.1})
    assert code == 409 and "fault" in body["error"]


def test_requests_refused_before_controller_runs(panel_factory):
    session, panel = panel_factory(phase="initialized")
    code, body = post(panel, "/api/base", {"vx": 0.1})
    assert code == 409 and "not running" in body["error"]


def test_hold_waits_for_controller_confirmation(panel_factory):
    session, panel = panel_factory()

    def controller():
        for _ in range(200):
            request = session.topics["request"].get()
            if request:
                session.topics["status"].put(dict(phase="running", request_id=request["id"], request_error=None))
                return
            time.sleep(.005)
    threading.Thread(target=controller, daemon=True).start()
    code, body = post(panel, "/api/hold")
    assert code == 200 and body["accepted"] is True
    assert session.topics["request"].get()["operation"] == "hold"


def test_controller_rejection_is_reported(panel_factory):
    session, panel = panel_factory()

    def controller():
        for _ in range(200):
            request = session.topics["request"].get()
            if request:
                session.topics["status"].put(dict(phase="running", request_id=request["id"],
                                                  request_error="Observation expired; reobserve"))
                return
            time.sleep(.005)
    threading.Thread(target=controller, daemon=True).start()
    code, body = post(panel, "/api/hold")
    assert code == 409 and "Observation expired" in body["error"]


def test_targets_refused_when_a_gripper_is_reported(panel_factory):
    """maver-mac would send gripper_open=0 (close) with every target: refuse while a gripper is present."""
    session, panel = panel_factory()
    session.options.backend = "hardware"
    row = session.topics["feedback"].get()
    row["measured"]["gripper_state"] = {"left": "open", "right": "absent"}
    session.topics["feedback"].put(row)
    code, body = post(panel, "/api/target", {"left": {"position_m": [0.3, 0.2, 0.8]}})
    assert code == 409 and "gripper" in body["error"]
    assert session.topics["request"].get() is None


def test_simulator_accepts_targets_although_it_reports_a_gripper(panel_factory):
    """The simulator derives gripper_state from MuJoCo jaw encoders and can never say 'absent'; with no hardware
    gripper to close, the guard applies to the real robot only."""
    session, panel = panel_factory()
    assert session.options.backend == "simulation"
    row = session.topics["feedback"].get()
    row["measured"]["gripper_state"] = {"left": "open", "right": "open"}
    session.topics["feedback"].put(row)
    code, body = post(panel, "/api/target", {"left": {"position_m": [0.3, 0.2, 0.8]}})
    assert not (code == 409 and "gripper" in body.get("error", ""))


def test_backend_fault_without_message_is_a_fault(panel_factory):
    # 2026-12-08: the backend published phase "fault" with no fault text while the controller's status still said
    # "running" (its one final put timed out). The state and every request must still report the fault.
    session, panel = panel_factory()
    session.topics["backend_status"].put(dict(phase="fault"))
    state = panel.state()
    assert state["phase"] == "fault" and "backend" in state["fault"]
    code, body = post(panel, "/api/base", {"vx": 0.1})
    assert code == 409 and "fault" in body["error"]


def test_supervisor_fault_reaches_the_panel(panel_factory):
    session, panel = panel_factory()
    session.health["fault"] = "control_final.json: HardwareSafetyError: test"
    assert panel.state()["fault"].startswith("control_final.json")
    code, body = post(panel, "/api/target", {})
    assert code == 409 and "fault" in body["error"]


def test_supervisor_detects_silent_faults(tmp_path, capsys):
    from maver_mac.session import Session

    class Supervisor:
        _check_faults = Session._check_faults
        _report_fault = Session._report_fault

    sup = Supervisor()
    sup.output, sup.health, sup.stop_event = tmp_path, dict(fault=None, components={}), threading.Event()
    sup.topics = {n: topics.make("hexfellow_deploy.topics.JsonTopic", n) for n in ("status", "backend_status")}
    try:
        sup.topics["status"].put(dict(phase="running"))
        sup.topics["backend_status"].put(dict(phase="running"))
        sup._check_faults()
        assert sup.health["fault"] is None
        # A final report appearing while the session runs is a fault, even if every topic still says "running".
        (tmp_path / "control_final.json").write_text(json.dumps(dict(phase="fault", fault="HardwareSafetyError: x")))
        sup._check_faults()
        assert sup.health["fault"] == "control_final.json: HardwareSafetyError: x"
        assert "FAULT (control_final.json)" in capsys.readouterr().out
        sup._check_faults()                                        # reported once
        assert capsys.readouterr().out == ""
        sup.topics["backend_status"].put(dict(phase="fault"))      # a bare phase is reported too
        sup._check_faults()
        assert "FAULT (backend_status)" in capsys.readouterr().out
    finally:
        for t in sup.topics.values():
            t.clean_up()


def test_move_to_is_speed_limited():
    # 2026-12-08: deploy's motion profile allows 2 m/s, so one far target was reached in ~0.5 s for 17 cm.
    # move_to now sends targets along a straight line at <= 0.1 m/s by default.
    import math
    from maver_mac import api
    sent = []
    pose = lambda p, q=(0., 0., 0., 1.): dict(position_m=list(p), quaternion_xyzw=list(q))
    now = {"left": pose([.2, .3, .6]), "right": pose([.2, -.3, .6])}
    client = api.MaverClient(url="http://127.0.0.1:1", token="t")
    client.tcp = lambda side=None: now if side is None else now[side]
    client._call = lambda path, body=None, timeout=5.: sent.append(body)
    client.state = lambda: dict(tcp={"left": now["left"], "right": pose([.2, -.3, .7])})
    q90 = [0., 0., math.sin(math.pi / 4), math.cos(math.pi / 4)]          # 90 deg about z
    t = time.monotonic()
    client.move_to(right=pose([.2, -.3, .7], q90))                         # 10 cm and 90 deg
    took = time.monotonic() - t
    steps = [b["right"] for b in sent]
    assert all(set(b) == {"right"} for b in sent)                          # the left hand is not commanded
    assert steps[-1]["position_m"] == [.2, -.3, .7] and steps[-1]["quaternion_xyzw"] == q90
    path = [now["right"]] + steps
    for a, b in zip(path, path[1:]):
        assert math.dist(a["position_m"], b["position_m"]) <= .1 * .1 + 1e-9                  # <= 0.1 m/s
        assert api._quat_angle(a["quaternion_xyzw"], b["quaternion_xyzw"]) <= .4 * .1 + 1e-9  # <= 0.4 rad/s
    assert len(steps) >= 40 and took >= 3.5                                # 90 deg at 0.4 rad/s ~ 3.9 s
    sent.clear()
    client.move_to(right=pose([.2, -.3, .7]), speed_m_s=None)              # explicit one-step target
    assert len(sent) == 1


# ------------------------------------------------------------------ arm jog (panel hold-to-move)
def _jog_panel(panel_factory, monkeypatch, tcp_box):
    """Panel whose measured hand poses come from tcp_box[0], with a controller that accepts every request."""
    session, panel = panel_factory()
    monkeypatch.setattr(panel, "_tcp", lambda measured: tcp_box[0])
    sent, stop = [], threading.Event()

    def controller():
        while not stop.is_set():
            request = session.topics["request"].get()
            if request and (not sent or sent[-1]["id"] != request["id"]):
                sent.append(request)
            if request:        # re-assert every tick: other writers of the status topic must not hide the answer
                session.topics["status"].put(dict(phase="running", request_id=request["id"], request_error=None))
            time.sleep(.002)
    threading.Thread(target=controller, daemon=True).start()
    return session, panel, sent, stop


def _pose(x, y, z):
    return dict(position_m=[x, y, z], quaternion_xyzw=[0., 0., 0., 1.])


def test_jog_steps_chain_from_the_previous_target(panel_factory, monkeypatch):
    tcp = [dict(left=_pose(.3, .2, .8), right=_pose(.3, -.2, .8))]
    session, panel, sent, stop = _jog_panel(panel_factory, monkeypatch, tcp)
    try:
        for _ in range(3):
            code, body = post(panel, "/api/jog", {"side": "left", "dz": 0.004})
            assert code == 200 and not body["lagging"]
        assert body["target"] == pytest.approx([.3, .2, .812])
        action = sent[-1]["action"]
        assert action["left"]["position_m"] == pytest.approx([.3, .2, .812])
        assert action["right"]["position_m"] == pytest.approx([.3, -.2, .8])   # the other hand stays
    finally:
        stop.set()


def test_jog_step_size_is_capped(panel_factory, monkeypatch):
    tcp = [dict(left=_pose(.3, .2, .8), right=_pose(.3, -.2, .8))]
    session, panel, sent, stop = _jog_panel(panel_factory, monkeypatch, tcp)
    try:
        for body in ({"side": "left", "dx": 0.01}, {"side": "left", "dx": 0.004, "dy": 0.004},
                     {"side": "left", "dz": float("nan")}, {"side": "middle", "dz": 0.001}):
            code, _ = post(panel, "/api/jog", body)
            assert code == 400, body
        assert not sent
    finally:
        stop.set()


def test_jog_stops_advancing_when_the_arm_does_not_follow(panel_factory, monkeypatch):
    tcp = [dict(left=_pose(.3, .2, .8), right=_pose(.3, -.2, .8))]   # measured pose never changes: arm blocked
    session, panel, sent, stop = _jog_panel(panel_factory, monkeypatch, tcp)
    import maver_mac.panel as panel_module
    monkeypatch.setattr(panel_module, "JOG_CHAIN_S", 30.)    # a slow (loaded) test machine must not break the chain
    try:
        targets = []
        for _ in range(10):
            code, body = post(panel, "/api/jog", {"side": "left", "dx": 0.005})
            assert code == 200, body
            targets.append(body["target"][0])
        assert body["lagging"]
        assert max(targets) - .3 <= panel_module_lag() + 0.005 + 1e-9
    finally:
        stop.set()


def panel_module_lag():
    from maver_mac.panel import JOG_MAX_LAG_M
    return JOG_MAX_LAG_M


def test_jog_restarts_from_the_measured_pose_after_hold(panel_factory, monkeypatch):
    tcp = [dict(left=_pose(.3, .2, .8), right=_pose(.3, -.2, .8))]
    session, panel, sent, stop = _jog_panel(panel_factory, monkeypatch, tcp)
    try:
        post(panel, "/api/jog", {"side": "left", "dz": 0.005})
        post(panel, "/api/hold")
        tcp[0] = dict(left=_pose(.31, .2, .8), right=_pose(.3, -.2, .8))
        code, body = post(panel, "/api/jog", {"side": "left", "dz": 0.005})
        assert code == 200 and body["target"] == pytest.approx([.31, .2, .805])
    finally:
        stop.set()


def test_jog_refused_in_drag_mode(panel_factory):
    session, panel = panel_factory(mode="drag")
    code, _ = post(panel, "/api/jog", {"side": "left", "dz": 0.001})
    assert code == 409
    assert session.topics["request"].get() is None
