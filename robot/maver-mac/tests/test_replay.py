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
    quat["right"] = Rotation.from_euler("z", np.linspace(0, 30, n).reshape(n, 1), degrees=True).as_quat()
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

    def move_to(self, left=None, right=None, wait=True, speed_m_s=None, **kw):
        if wait:                                          # anchored replays: one slow, speed-capped move first
            self.start_moves = getattr(self, "start_moves", []) + [dict(left=left, right=right, **kw)]
            self.tcp_now = dict(left=dict(left), right=dict(right))
            return self.tcp_now
        assert speed_m_s is None                          # the replay streams small steps directly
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


def test_replay_refuses_paths_faster_than_its_cap():
    fast = _traj(n=20)                                    # right hand 10 cm in 0.4 s = 0.25 m/s
    targets = replay.arm_targets(fast, TCP0, 0, len(fast.t_rec))
    problems = replay.check_speeds(targets, fast.rate_hz)
    assert problems and "m/s" in problems[0]
    slow = _traj(n=100)                                   # 10 cm in 2 s = 0.05 m/s, 30 deg in 2 s
    assert replay.check_speeds(replay.arm_targets(slow, TCP0, 0, 100), slow.rate_hz) == []
    with pytest.raises(replay.ReplayStopped):
        player = replay.Replayer(fast, FakeClient(), {}, say=lambda *_: None)
        player.plan_arms()


def test_plan_arms_accepts_the_per_step_acceptance_wait():
    """deploy shows phase waiting_for_acceptance for a few ms every step: the session is running (2026-12-09)."""
    class Waiting(FakeClient):
        def __init__(self, phase):
            super().__init__()
            self.phase = phase

        def state(self):
            return dict(super().state(), phase=self.phase)

    slow = _traj(n=100)
    assert replay.Replayer(slow, Waiting("waiting_for_acceptance"), {}, say=lambda *_: None).plan_arms()
    with pytest.raises(replay.ReplayStopped):
        replay.Replayer(slow, Waiting("starting"), {}, say=lambda *_: None).plan_arms()


# ------------------------------------------------------------------ grip mode
def test_find_holds_merges_short_pauses_and_needs_both_tips():
    t = np.arange(0, 10, .01)
    f = np.zeros((len(t), 2))
    f[(t >= 1) & (t < 3)] = 2.0                         # a hold 1..3 s
    f[(t >= 3) & (t < 3.2)] = 0.0                       # a 0.2 s pause: same hold
    f[(t >= 3.2) & (t < 4)] = 1.5
    f[(t >= 6) & (t < 8), 0] = 5.0                      # one tip only: a hand on one finger, not an object
    holds = replay.find_holds(t, f)
    assert len(holds) == 1 and holds[0][0] == pytest.approx(1.0) and holds[0][1] == pytest.approx(3.99, abs=.02)
    assert holds[0][2] == pytest.approx(2.0)


def test_forces_survive_save_load_and_old_files_have_none(tmp_path):
    traj = _traj(n=500, rate=50., slowdown=1.)
    traj.force = {s: np.zeros((500, 2)) for s in replay.SIDES}
    traj.force["left"][100:300] = 3.0                     # recording 2..6 s
    traj.save(tmp_path / "t.npz")
    back = replay.Trajectory.load(tmp_path / "t.npz")
    h = back.holds()
    assert h["right"] == [] and len(h["left"]) == 1 and h["left"][0][:2] == pytest.approx((2.0, 5.98), abs=.03)
    assert back.holds(start_at=7.)["left"] == []
    traj.force = None
    traj.save(tmp_path / "old.npz")
    assert replay.Trajectory.load(tmp_path / "old.npz").holds() is None


def _script(*args, timeout=120):
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / "scripts" / "replay_umi.py"
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True,
                          timeout=timeout)


def _grip_traj(tmp_path, slowdown=1.):
    """6 s: fingers open at 20 deg, close to 8 deg (an object 12 deg wide stops them) for 1.5..4.5 s, open again."""
    n, rate = 300, 50.
    traj = _traj(n=n, rate=rate, slowdown=slowdown)
    t = np.arange(n) / rate                                         # recording seconds
    traj.t_rec, traj.t_replay = t, t * slowdown
    closing = np.clip(np.minimum(t - 1.0, 5.0 - t), 0, .5) / .5    # 0 -> 1 -> 0 ramps
    for s in replay.SIDES:
        traj.opening[s] = 20. - 12. * closing
    traj.force = {s: np.where((closing > .6)[:, None], 3.0, 0.0) * np.ones((n, 2)) for s in replay.SIDES}
    traj.save(tmp_path / "grip.npz")
    return tmp_path / "grip.npz"


def test_grip_replay_holds_an_object_on_the_software_grippers(tmp_path):
    import json
    path = _grip_traj(tmp_path)
    out = _script("run", path, "--grippers-only", "--jaws-empty", "--yes", "--sim-grippers", "--grip", 6,
                  "--sim-object", 12.0, "--log-dir", tmp_path / "log")
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert "Grip mode ON" in out.stdout and "load cells: Zeroed" in out.stdout
    final = json.loads((tmp_path / "log" / "final.json").read_text())
    assert final["status"] == "ok", final
    for name in ("003L", "003R"):
        assert final["grip_mode"][name]["contacts"] >= 1            # each gripper felt the object
        assert 0.5 < final["grip_mode"][name]["peak_n"] < 6 * 1.5   # and squeezed it, near the limit at most
    rows = [json.loads(line) for line in open(tmp_path / "log" / "replay.jsonl")]
    held = [r["grip"]["left"] for r in rows if r["grip"].get("left", {}).get("contact")]
    assert held and min(h["measured"][0] for h in held) > 11.0       # the object stops the fingers at ~12 deg


def test_grip_refuses_holds_longer_than_the_driver_allows(tmp_path):
    path = _grip_traj(tmp_path, slowdown=50.)                       # the 3 s hold lasts 150 s in the replay
    out = _script("run", path, "--grippers-only", "--jaws-empty", "--yes", "--sim-grippers", "--grip", 6,
                  "--log-dir", tmp_path / "log")
    assert out.returncode != 0 and "longest hold" in out.stdout + out.stderr


def test_grip_refuses_trajectories_without_forces(tmp_path):
    traj = _traj(n=100)
    traj.save(tmp_path / "old.npz")
    out = _script("run", tmp_path / "old.npz", "--grippers-only", "--jaws-empty", "--yes", "--sim-grippers",
                  "--grip", 6, "--log-dir", tmp_path / "log")
    assert out.returncode != 0 and "prepare it again" in out.stdout + out.stderr


# ------------------------------------------------------------------ anchored on a bottle
def _anchored_traj():
    from scipy.spatial.transform import Rotation as R
    traj = _traj(n=1000, rate=50.)                                   # 20 s at 1x
    traj.pos = {"left": np.tile([.4, .3, 1.], (1000, 1)), "right": np.tile([.4, -.3, 1.2], (1000, 1))}
    traj.quat = {s: np.tile(R.from_euler("z", 10, degrees=True).as_quat(), (1000, 1)) for s in replay.SIDES}
    return traj


def test_anchored_replay_moves_to_the_first_pose_then_streams(tmp_path):
    from maver_mac import anchor
    traj, client = _anchored_traj(), FakeClient()
    place, mount = anchor.Placement(cap_m=(.45, 0., .75)), anchor.RobotMount(pad_z_m=.05)
    player = replay.Replayer(traj, client, {}, duration=1., log_dir=tmp_path / "log", say=lambda *_: None,
                             anchor=(place, mount), table_z=.5)
    summary = player.run()
    assert summary["status"] == "ok", summary
    assert len(client.start_moves) == 3                               # up, across, down, before the stream
    up, across, down = (m["right"]["position_m"] for m in client.start_moves)
    assert np.allclose(up[:2], TCP0["right"]["position_m"][:2])       # straight up from where it was
    assert up[2] >= .5 + replay.START_CLEAR_M - 1e-9 and across[2] == up[2]
    assert np.allclose(down, player.targets["right"][0][0])
    _, pads = anchor.anchored_targets(traj, place, mount)
    assert np.allclose(np.median(pads["right"][1][(traj.t_rec >= 7) & (traj.t_rec <= 15)], axis=0), [.45, 0, .75])


def test_anchored_replay_refuses_pads_under_the_table(tmp_path):
    from maver_mac import anchor
    traj, client = _anchored_traj(), FakeClient()
    place = anchor.Placement(cap_m=(.45, 0., .75), hold_below_cap_m=.2)  # left pads at 0.55 m
    player = replay.Replayer(traj, client, {}, say=lambda *_: None, anchor=(place, anchor.RobotMount()), table_z=.54)
    with pytest.raises(replay.ReplayStopped, match="under the table"):
        player.plan_arms()
    assert client.sent == [] and not getattr(client, "start_moves", [])
