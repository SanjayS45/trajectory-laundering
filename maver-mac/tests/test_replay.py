"""replay.py without a robot: maths on synthetic data, and the streaming loop with a fake arm session and the UMI
driver's software grippers (sim_board)."""
import struct
import threading
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from maver_mac import replay


# ------------------------------------------------------------------ protobuf
def _key(n, w):
    return bytes([(n << 3) | w])


def _ld(n, payload):
    assert len(payload) < 128
    return _key(n, 2) + bytes([len(payload)]) + payload


def _vec(*xs):
    return b"".join(_key(i + 1, 1) + struct.pack("<d", x) for i, x in enumerate(xs) if x != 0.)


def test_decode_frame_transforms():
    tf = (_ld(2, b"floor") + _ld(3, b"right_controller") + _ld(4, _vec(.7, -.8, 1.2))
          + _ld(5, _vec(0., .6, 0., .8)))        # zero fields left out, as proto3 does
    msg = _ld(1, tf) + _ld(1, _ld(3, b"head") + _ld(4, _vec(1., 2., 3.)) + _ld(5, _vec(0., 0., 0., 1.)))
    out = replay.decode_frame_transforms(msg)
    assert out["right_controller"] == ([.7, -.8, 1.2], [0., .6, 0., .8])
    assert out["head"] == ([1., 2., 3.], [0., 0., 0., 1.])


# ------------------------------------------------------------------ cleaning
def test_tracking_gaps_frozen_and_spike():
    t = np.arange(0, 3, .01)
    p = np.stack([t * .1, np.zeros_like(t), np.ones_like(t)], axis=1)
    p[:50] = [-.5, 0., 1.]               # frozen from the start for 0.5 s (stale value), then a jump
    p[150:200] = p[150]                  # frozen in the middle for 0.5 s, then a jump
    p[250, 1] = .5                       # one-sample spike, 50 m/s away and back
    valid, gaps = replay.find_tracking_gaps(t, p)
    assert not valid[:50].any() and valid[50]           # leading run: all stale, until it moves
    assert valid[150] and not valid[151:200].any()      # the run's first sample is the last real reading
    assert not valid[250] and valid[249] and valid[251]
    assert [round(a, 2) for a, _ in gaps] == [0., 1.5]
    assert valid.sum() == len(t) - 50 - 49 - 1


def test_short_pause_is_not_a_gap():
    t = np.arange(0, 1, .01)
    p = np.zeros((len(t), 3))
    p[50:] = [.01, 0, 0]                 # a hand held still for 0.5 s, then moved 1 cm
    p[:, 0] += np.where(np.arange(len(t)) % 2 == 0, 0, 1e-5)   # tracking noise: never exactly frozen
    valid, gaps = replay.find_tracking_gaps(t, p)
    assert valid.all() and gaps == []


# ------------------------------------------------------------------ frames and targets
def test_forward_axes_from_head_yaw():
    head = Rotation.from_euler("z", 90, degrees=True).as_quat()[None].repeat(10, axis=0)   # facing floor +y
    M = replay.forward_axes(head)
    assert np.allclose(M @ [0, 1, 0], [1, 0, 0])        # floor +y is robot forward
    assert np.allclose(M @ [-1, 0, 0], [0, 1, 0])       # floor -x is robot left
    assert np.allclose(M @ [0, 0, 1], [0, 0, 1])
    assert np.isclose(np.linalg.det(M), 1.)


def _traj(n=100, rate=50., slowdown=1.):
    t = np.arange(n) / rate
    pos = {s: np.zeros((n, 3)) for s in replay.SIDES}
    pos["right"][:, 0] = np.linspace(0, .1, n)          # right hand 10 cm forward
    quat = {s: np.tile([0, 0, 0, 1.], (n, 1)) for s in replay.SIDES}
    quat["right"] = Rotation.from_euler("z", np.linspace(0, 30, n), degrees=True).as_quat()
    opening = {s: np.linspace(10, 20, n) for s in replay.SIDES}
    shear = {s: np.zeros(n) for s in replay.SIDES}
    return replay.Trajectory(meta=dict(slowdown=slowdown, rate_hz=rate), t_replay=t, t_rec=t / slowdown,
                             pos=pos, quat=quat, opening=opening, shear=shear)


TCP0 = {"left": dict(position_m=[.4, .3, 1.], quaternion_xyzw=[0, 0, 0, 1.]),
        "right": dict(position_m=[.4, -.3, 1.], quaternion_xyzw=Rotation.from_euler("x", 90, degrees=True).as_quat().tolist())}


def test_arm_targets_relative_to_start():
    traj = _traj()
    i0, i1 = traj.window(start_at=.5)
    out = replay.arm_targets(traj, TCP0, i0, i1, scale=.5)
    p, q = out["right"]
    assert np.allclose(p[0], TCP0["right"]["position_m"])                    # starts where the arm is
    assert np.allclose(q[0], TCP0["right"]["quaternion_xyzw"]) or np.allclose(q[0], -np.asarray(TCP0["right"]["quaternion_xyzw"]))
    moved = .5 * (traj.pos["right"][-1, 0] - traj.pos["right"][i0, 0])
    assert np.allclose(p[-1], np.add(TCP0["right"]["position_m"], [moved, 0, 0]))
    turned = (Rotation.from_quat(q[-1]) * Rotation.from_quat(TCP0["right"]["quaternion_xyzw"]).inv())
    assert np.isclose(np.degrees(turned.magnitude()), 30 * (1 - i0 / (len(traj.t_rec) - 1)), atol=.01)
    assert np.allclose(out["left"][0], TCP0["left"]["position_m"])            # left hand did not move


def test_envelope_refuses_low_targets():
    traj = _traj()
    low = {s: dict(v, position_m=[v["position_m"][0], v["position_m"][1], .31]) for s, v in TCP0.items()}
    problems = replay.check_envelope(replay.arm_targets(traj, low, 0, len(traj.t_rec)))
    assert problems and "height" in problems[0]
    assert replay.check_envelope(replay.arm_targets(traj, TCP0, 0, len(traj.t_rec))) == []


def test_finger_angles_match_hand_calculation():
    # finger L = encoder L + 0.373 (wrapped); finger R = -(encoder R - 0.373); opening = mean, shear = half difference
    opening, shear = replay.finger_angles([16.233], [-11.369])
    L, R = 16.233 + .373, 11.369 + .373
    assert np.isclose(opening[0], (L + R) / 2, atol=1e-6)
    assert np.isclose(shear[0], (L - R) / 2, atol=1e-6)


def test_window_and_save_load(tmp_path):
    traj = _traj(n=500, rate=50., slowdown=10.)             # 10 s of replay = 1 s of recording
    assert np.isclose(traj.t_replay[-1], 10 * traj.t_rec[-1])
    i0, i1 = traj.window(start_at=.2, duration=.3)
    assert np.isclose(traj.t_rec[i0], .2) and np.isclose(traj.t_rec[i1 - 1], .5)
    traj.save(tmp_path / "t.npz")
    back = replay.Trajectory.load(tmp_path / "t.npz")
    assert back.meta == traj.meta and np.array_equal(back.quat["right"], traj.quat["right"])
    rep = replay.report(back)
    assert rep["sides"]["right"]["hand_travel_from_start_m"]["max"] == pytest.approx(.1, abs=1e-3)


# ------------------------------------------------------------------ the streaming loop
class FakeClient:
    """Stands in for MaverClient: hands move straight to each target. fail_after: raise a controller fault."""

    def __init__(self, fail_after=None):
        self.tcp_now = {s: dict(v) for s, v in TCP0.items()}
        self.sent, self.holds, self.fail_after = [], 0, fail_after

    def state(self):
        return dict(phase="running", fault=None, tcp=self.tcp())

    def tcp(self, side=None):
        return self.tcp_now if side is None else self.tcp_now[side]

    def move_to(self, left=None, right=None, wait=True):
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            raise replay.ReplayStopped("controller fault: test")
        self.sent.append(dict(left=left, right=right))
        self.tcp_now = dict(left=dict(left), right=dict(right))
        return self.tcp_now

    def hold(self):
        self.holds += 1


def _sim_grippers(tmp_path):
    driver = replay._driver_module("driver")
    from umi_gripper_driver import config, facts, sim_board
    cfg = config.DriverConfig.load(None, state_dir=str(tmp_path / "state"), contact_check_at_startup=False)
    world = sim_board.SimWorld()
    out = {}
    for side, name in (("left", "003L"), ("right", "003R")):
        board = sim_board.SimBoard(world, facts.by_name(name), start_opening=15.0)
        g = driver.Gripper(facts.by_name(name), cfg, (lambda b=board: sim_board.SimTransport(b)),
                           str(tmp_path / "grippers"), allow_torque=True)
        g.startup(jaws_empty=True)
        out[side] = g
    return out


def _close(grippers):
    for g in grippers.values():
        g.shutdown()
        g.close()


def test_replay_runs_to_the_end(tmp_path):
    traj = _traj(n=100)                                   # 2 s
    client, grippers = FakeClient(), _sim_grippers(tmp_path)
    try:
        summary = replay.Replayer(traj, client, grippers, log_dir=tmp_path / "log", say=lambda *_: None).run()
        jaw = grippers["right"].measured_jaw()
    finally:
        _close(grippers)
    assert summary["status"] == "ok", summary
    assert summary["counts"]["arm_rejected"] == 0 and summary["counts"]["arm_sent"] >= 15
    assert summary["max_gripper_gap_s"] < .1             # inside the driver's 0.1 s command lease
    assert client.holds == 1
    assert np.allclose(client.sent[-1]["right"]["position_m"], [.5, -.3, 1.], atol=1e-6)
    assert abs(jaw[0] - 20.) < 3.                         # fingers followed toward the last opening
    assert (tmp_path / "log" / "final.json").exists() and (tmp_path / "log" / "replay.jsonl").stat().st_size > 0


def test_arm_fault_stops_both(tmp_path):
    traj = _traj(n=250)                                   # 5 s
    client, grippers = FakeClient(fail_after=5), _sim_grippers(tmp_path)
    driver = replay._driver_module("driver")
    try:
        t = time.monotonic()
        summary = replay.Replayer(traj, client, grippers, say=lambda *_: None).run()
        took = time.monotonic() - t
        states = {g.state for g in grippers.values()}
    finally:
        _close(grippers)
    assert summary["status"] == "stopped" and "fault" in summary["reason"]
    assert took < 4. and client.holds == 1
    assert states <= {driver.HOLDING}                     # stream ended, no lease fault


def test_gripper_fault_stops_arms(tmp_path):
    traj = _traj(n=250)
    client, grippers = FakeClient(), _sim_grippers(tmp_path)
    def say(text):                                        # once streaming: an operator limp latches a fault on 003R
        if text.startswith("replay running"):
            threading.Timer(.8, grippers["right"].limp).start()
    try:
        summary = replay.Replayer(traj, client, grippers, say=say).run()
    finally:
        _close(grippers)
    assert summary["status"] == "stopped" and "003R fault" in summary["reason"]
    assert client.holds == 1 and len(client.sent) < 30


def test_needs_something_to_replay():
    with pytest.raises(ValueError):
        replay.Replayer(_traj(), None, {}).run()
