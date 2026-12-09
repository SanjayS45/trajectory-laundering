"""Open-loop replay of a recorded UMI session on the robot's two arms and the UMI grippers 003L/003R.

Two parts:

* ``prepare()`` reads a session's MCAP chunks and turns them into a ``Trajectory``. It works on the computer only
  and never touches the robot. The trajectory holds the hand poses (rotated into robot axes), the finger opening and
  shear, on an even time grid that is ``slowdown`` times slower than the recording.
* ``Replayer`` streams a trajectory: arm targets ~10 times a second through a running ``maver-mac robot api``
  session (``MaverClient``), gripper targets 50 times a second through the UMI driver (``Gripper.set_target``).

Open loop: no camera and no force is used. The arms copy each hand's *motion* relative to where the arm is when the
replay starts, not the recorded room position. Grippers copy the recorded finger angles, board L to board L (the
recording grippers are the same board design as 003L/003R). The driver clamps every streamed target to stay just
above finger contact, so a recorded grasp never squeezes.

Every limit stays where it was: deploy's IK speed limits and command envelope, the driver's 30 deg/s cap, contact
floor and 0.1 s command lease (if the gripper stream stops, the gripper faults and goes limp).
"""
from __future__ import annotations

import json
import math
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import PROJECT_ROOT

SIDES = ("left", "right")
TF_FRAMES = {"head": "head", "left": "left_controller", "right": "right_controller"}
SENSOR_TOPICS = {"/left/sensors": "left", "/right/sensors": "right"}

# Limits used by the report (the robot enforces its own; these only tell you how closely it can follow).
ARM_LIMIT_M_S = 0.15            # deploy ik_core.target_linear_velocity_limit default
ARM_LIMIT_RAD_S = 0.45          # deploy ik_core.target_angular_velocity_limit default
FINGER_LIMIT_DEG_S = 30.0       # UMI driver speed cap (config.speed_cap_pct 9)
OPENING_RANGE = (-3.0, 34.0)    # driver: closed stop and encoder clamp (safety.clamp_grip)
Z_ENVELOPE = (0.32, 1.78)       # deploy's 0.3..1.8 m command envelope with 2 cm margin

FROZEN_MIN_S = 0.2              # a position that does not change at all for this long is lost tracking
JUMP_M_S = 3.0                  # a single sample that jumps away and back faster than this is a glitch
SMOOTH_S = 0.10                 # hand pose moving average (recording time)
FINGER_SMOOTH_S = 0.04          # finger angle moving average (recording time)
FORWARD_WINDOW_S = 1.0          # head yaw averaged over the recording's first second defines "forward"

ARM_HZ = 10.0


# ======================================================================== reading the recording
def _varint(b, i):
    result = shift = 0
    while True:
        c = b[i]
        i += 1
        result |= (c & 0x7f) << shift
        shift += 7
        if c < 0x80:
            return result, i


def pb_fields(b):
    """Minimal protobuf wire decoder: [(field number, wire type, value)]. Doubles for type 1, floats for type 5."""
    i, out = 0, []
    while i < len(b):
        key, i = _varint(b, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(b, i)
        elif wire == 1:
            value = struct.unpack("<d", b[i:i + 8])[0]
            i += 8
        elif wire == 2:
            n, i = _varint(b, i)
            value = bytes(b[i:i + n])
            i += n
        elif wire == 5:
            value = struct.unpack("<f", b[i:i + 4])[0]
            i += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        out.append((number, wire, value))
    return out


def decode_frame_transforms(data):
    """foxglove.FrameTransforms -> {child frame: (translation xyz, quaternion xyzw)}."""
    out = {}
    for number, _, transform in pb_fields(data):
        if number != 1:
            continue
        child, translation, rotation = None, {}, {}
        for n, _, v in pb_fields(transform):
            if n == 3:
                child = v.decode()
            elif n == 4:
                translation = {k: x for k, _, x in pb_fields(v)}
            elif n == 5:
                rotation = {k: x for k, _, x in pb_fields(v)}
        if child is not None:      # proto3 leaves out zero values
            out[child] = ([translation.get(k, 0.) for k in (1, 2, 3)], [rotation.get(k, 0.) for k in (1, 2, 3, 4)])
    return out


def read_recording(session_dir):
    """All chunks of one session, in time order: hand/head poses from /tf, raw finger encoders from /*/sensors."""
    from mcap.reader import make_reader     # only needed here: pip install mcap (maver-mac[replay])
    chunks = sorted(Path(session_dir).glob("*/data.mcap"))
    if not chunks:
        raise FileNotFoundError(f"no */data.mcap chunks under {session_dir}")
    frame_to_key = {v: k for k, v in TF_FRAMES.items()}
    poses = {k: [] for k in TF_FRAMES}
    encoders = {s: [] for s in SIDES}
    info = None
    for path in chunks:
        with open(path, "rb") as f:
            for _, channel, message in make_reader(f).iter_messages(
                    topics=["/tf", *SENSOR_TOPICS, "/session/info"]):
                t = message.log_time * 1e-9
                if channel.topic == "/tf":
                    for child, (p, q) in decode_frame_transforms(message.data).items():
                        if child in frame_to_key and np.linalg.norm(q) > .5:
                            poses[frame_to_key[child]].append([t, *p, *q])
                elif channel.topic == "/session/info":
                    info = info or json.loads(message.data)
                else:
                    row = json.loads(message.data)
                    enc = row.get("encodersDeg") or [None, None]
                    if None not in enc:
                        encoders[SENSOR_TOPICS[channel.topic]].append([t, float(enc[0]), float(enc[1])])

    def tidy(rows, what):
        a = np.asarray(rows, dtype=float)
        if len(a) < 10:
            raise ValueError(f"{what}: only {len(a)} samples in {session_dir}")
        a = a[np.argsort(a[:, 0], kind="stable")]
        return a[np.concatenate([[True], np.diff(a[:, 0]) > 0])]     # drop repeated timestamps
    return dict(chunks=[str(c) for c in chunks], info=info,
                poses={k: tidy(v, f"/tf {TF_FRAMES[k]}") for k, v in poses.items()},
                encoders={s: tidy(v, f"/{s}/sensors") for s, v in encoders.items()})


# ======================================================================== cleaning and resampling
def find_tracking_gaps(t, p, frozen_min_s=FROZEN_MIN_S, jump_m_s=JUMP_M_S):
    """Which position samples are not real tracking. Returns (valid mask, [(start s, duration s)]).

    * Frozen: the position repeats exactly for frozen_min_s or longer (the headset lost the controller's position
      while its orientation kept updating). The first sample of a run is the last real reading and stays valid,
      unless the run starts the recording.
    * Spike: one sample that jumps away and straight back faster than jump_m_s.
    """
    n = len(t)
    valid = np.ones(n, bool)
    gaps = []
    same = np.all(np.abs(np.diff(p, axis=0)) < 1e-9, axis=1)       # same[i]: sample i+1 repeats sample i
    i = 0
    while i < n - 1:
        if not same[i]:
            i += 1
            continue
        j = i
        while j < n - 1 and same[j]:
            j += 1                                                  # samples i..j are identical
        if t[j] - t[i] >= frozen_min_s:
            valid[(i if i == 0 else i + 1):j + 1] = False
            gaps.append((float(t[i] - t[0]), float(t[j] - t[i])))
        i = j
    dt = np.diff(t)
    speed = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(dt, 1e-6)
    spikes = np.flatnonzero((speed[:-1] > jump_m_s) & (speed[1:] > jump_m_s)) + 1
    valid[spikes] = False
    return valid, gaps


def _moving_average(a, window):
    if window <= 1:
        return a
    k = window // 2
    padded = np.concatenate([np.repeat(a[:1], k, axis=0), a, np.repeat(a[-1:], k, axis=0)])
    kernel = np.ones(2 * k + 1) / (2 * k + 1)
    if a.ndim == 1:
        return np.convolve(padded, kernel, mode="valid")
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(a.shape[1])], axis=1)


def _smooth_quaternions(q, window):
    """Moving average of unit quaternions (xyzw), sign-aligned to their neighbours first, then normalised."""
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    q = _moving_average(q, window)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def forward_axes(head_quat_xyzw):
    """M (3x3): rows are robot x (forward), y (left), z (up) expressed in the recording's floor frame.

    Forward = the head's x axis (the headset's facing direction in /tf), flattened onto the floor, averaged."""
    x_axes = Rotation.from_quat(head_quat_xyzw).apply([1., 0., 0.])
    f = x_axes[:, :2].mean(axis=0)
    if np.linalg.norm(f) < 1e-3:
        raise ValueError("head facing direction is vertical: can't define forward")
    f = np.array([*f / np.linalg.norm(f), 0.])
    up = np.array([0., 0., 1.])
    return np.stack([f, np.cross(up, f), up])


def finger_angles(enc_l, enc_r):
    """Raw encoder angles (as /*/sensors encodersDeg) -> (opening, shear) in board terms, using the UMI driver's
    own conversion (umi_gripper_driver/angles.py)."""
    angles = _driver_module("angles")
    L = np.array([angles.finger_l(e) for e in np.atleast_1d(enc_l)])
    R = np.array([angles.finger_r(e) for e in np.atleast_1d(enc_r)])
    return angles.jaw(L, R)


def _driver_module(name):
    root = str(PROJECT_ROOT.parent)                     # repository root, which holds umi_gripper_driver
    if root not in sys.path:
        sys.path.insert(0, root)
    import importlib
    return importlib.import_module(f"umi_gripper_driver.{name}")


# ======================================================================== the trajectory
@dataclass
class Trajectory:
    """Even grid at `rate_hz` in replay time. Hand poses are in robot axes (floor frame rotated by M), absolute;
    the replay uses them relative to its starting sample."""
    meta: dict
    t_replay: np.ndarray            # (N,) s from the trajectory's start
    t_rec: np.ndarray               # (N,) recording time, s from the recording's start
    pos: dict                       # side -> (N, 3) m
    quat: dict                      # side -> (N, 4) xyzw
    opening: dict                   # side -> (N,) deg, board terms
    shear: dict                     # side -> (N,) deg, board terms

    @property
    def rate_hz(self):
        return float(self.meta["rate_hz"])

    def save(self, path):
        arrays = dict(t_replay=self.t_replay, t_rec=self.t_rec, meta=np.array(json.dumps(self.meta)))
        for s in SIDES:
            arrays.update({f"{s}_pos": self.pos[s], f"{s}_quat": self.quat[s],
                           f"{s}_opening": self.opening[s], f"{s}_shear": self.shear[s]})
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(meta=json.loads(str(z["meta"])), t_replay=z["t_replay"], t_rec=z["t_rec"],
                   pos={s: z[f"{s}_pos"] for s in SIDES}, quat={s: z[f"{s}_quat"] for s in SIDES},
                   opening={s: z[f"{s}_opening"] for s in SIDES}, shear={s: z[f"{s}_shear"] for s in SIDES})

    def window(self, start_at=0., duration=None):
        """Index range [i0, i1) for a part of the recording (recording seconds from the trajectory start)."""
        rec = self.t_rec - self.t_rec[0]
        i0 = int(np.searchsorted(rec, start_at - 1e-9))
        i1 = len(rec) if duration is None else int(np.searchsorted(rec, start_at + duration + 1e-9))
        if not 0 <= i0 < i1 - 1:
            raise ValueError(f"empty window: start {start_at} s, duration {duration} s, recording {rec[-1]:.1f} s")
        return i0, i1


def prepare(session_dir, slowdown=10., rate_hz=50.):
    """Recording -> Trajectory, `slowdown` times slower than real time, sampled at `rate_hz` in replay time."""
    if slowdown < 1:
        raise ValueError("slowdown must be >= 1 (the replay never runs faster than the recording)")
    rec = read_recording(session_dir)
    poses, encoders = rec["poses"], rec["encoders"]
    t_start = max(a[0, 0] for a in [*poses.values(), *encoders.values()])
    t_end = min(a[-1, 0] for a in [*poses.values(), *encoders.values()])
    step = 1. / (rate_hz * slowdown)                        # recording seconds per replay sample
    grid = np.arange(t_start, t_end, step)
    pose_window = max(1, round(SMOOTH_S / step))
    finger_window = max(1, round(FINGER_SMOOTH_S / step))

    def pose_on_grid(a):
        valid, gaps = find_tracking_gaps(a[:, 0], a[:, 1:4])
        good = a[valid]
        p = np.stack([np.interp(grid, good[:, 0], good[:, 1 + c]) for c in range(3)], axis=1)
        q = Slerp(a[:, 0], Rotation.from_quat(a[:, 4:8]))(np.clip(grid, a[0, 0], a[-1, 0])).as_quat()
        return _moving_average(p, pose_window), _smooth_quaternions(q, pose_window), gaps

    head_p, head_q, _ = pose_on_grid(poses["head"])
    first = grid - grid[0] <= FORWARD_WINDOW_S
    M = forward_axes(head_q[first])
    M_rot = Rotation.from_matrix(M)
    pos, quat, opening, shear, gaps = {}, {}, {}, {}, {}
    for s in SIDES:
        p, q, gaps[s] = pose_on_grid(poses[s])
        pos[s] = p @ M.T
        quat[s] = (M_rot * Rotation.from_quat(q) * M_rot.inv()).as_quat()
        e = encoders[s]
        enc_l = np.interp(grid, e[:, 0], np.unwrap(e[:, 1], period=360.))
        enc_r = np.interp(grid, e[:, 0], np.unwrap(e[:, 2], period=360.))
        o, sh = finger_angles(enc_l, enc_r)
        opening[s] = _moving_average(np.asarray(o, float), finger_window)
        shear[s] = _moving_average(np.asarray(sh, float), finger_window)
    t_rec = grid - rec_start(rec)
    meta = dict(session_dir=str(Path(session_dir).resolve()), chunks=rec["chunks"], slowdown=float(slowdown),
                rate_hz=float(rate_hz), recording_span_s=[float(t_rec[0]), float(t_rec[-1])],
                forward_axes_floor_frame=M.tolist(), filled_tracking_gaps=gaps,
                task=(rec["info"] or {}).get("sop", {}).get("task_title"),
                headset=(rec["info"] or {}).get("headset"),
                created=time.strftime("%Y-%m-%d %H:%M:%S"))
    return Trajectory(meta=meta, t_replay=(grid - grid[0]) * slowdown, t_rec=t_rec,
                      pos=pos, quat=quat, opening=opening, shear=shear)


def rec_start(rec):
    return min(a[0, 0] for a in [*rec["poses"].values(), *rec["encoders"].values()])


# ======================================================================== report
def _stats(x):
    x = np.asarray(x, float)
    return dict(p50=round(float(np.percentile(x, 50)), 3), p95=round(float(np.percentile(x, 95)), 3),
                p99=round(float(np.percentile(x, 99)), 3), max=round(float(x.max()), 3))


def report(traj, start_at=0., duration=None, scale=1.):
    """How closely the robot can follow, at replay speed: speeds against the limits, reach, finger ranges."""
    i0, i1 = traj.window(start_at, duration)
    k = max(1, round(traj.rate_hz / ARM_HZ))                # compare samples 0.1 s apart (the arm command rate)
    dt = k / traj.rate_hz
    out = dict(replay_s=round(float(traj.t_replay[i1 - 1] - traj.t_replay[i0]), 1),
               recording_s=[round(float(traj.t_rec[i0]), 2), round(float(traj.t_rec[i1 - 1]), 2)],
               slowdown=traj.meta["slowdown"], scale=scale, sides={})
    for s in SIDES:
        p = traj.pos[s][i0:i1:k] * scale
        r = Rotation.from_quat(traj.quat[s][i0:i1:k])
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt
        w = (r[1:] * r[:-1].inv()).magnitude() / dt
        o, sh = traj.opening[s][i0:i1], traj.shear[s][i0:i1]
        L, R = o + sh, o - sh
        fv = np.abs(np.diff(np.stack([L[::k], R[::k]], axis=1), axis=0)) / dt
        rel = traj.pos[s][i0:i1] - traj.pos[s][i0]
        out["sides"][s] = dict(
            hand_speed_m_s=_stats(v), hand_speed_over_limit_pct=round(100 * float(np.mean(v > ARM_LIMIT_M_S)), 2),
            wrist_rate_deg_s=_stats(np.degrees(w)),
            wrist_rate_over_limit_pct=round(100 * float(np.mean(w > ARM_LIMIT_RAD_S)), 2),
            finger_speed_deg_s=_stats(fv), finger_speed_over_limit_pct=round(
                100 * float(np.mean(fv > FINGER_LIMIT_DEG_S)), 2),
            hand_travel_from_start_m=dict(
                max=round(float(np.linalg.norm(rel, axis=1).max() * scale), 3),
                x=[round(float(rel[:, 0].min() * scale), 3), round(float(rel[:, 0].max() * scale), 3)],
                y=[round(float(rel[:, 1].min() * scale), 3), round(float(rel[:, 1].max() * scale), 3)],
                z=[round(float(rel[:, 2].min() * scale), 3), round(float(rel[:, 2].max() * scale), 3)]),
            wrist_turn_from_start_deg_max=round(float(np.degrees(
                (Rotation.from_quat(traj.quat[s][i0:i1]) * Rotation.from_quat(traj.quat[s][i0]).inv()).magnitude().max())), 1),
            opening_deg=[round(float(o.min()), 2), round(float(o.max()), 2)],
            shear_deg=[round(float(sh.min()), 2), round(float(sh.max()), 2)],
            # The driver clamps the opening to its range and trims shear so neither finger passes the clamp angle.
            opening_clamped_pct=round(100 * float(np.mean((o < OPENING_RANGE[0]) | (o > OPENING_RANGE[1]))), 2),
            shear_clamped_pct=round(100 * float(np.mean(
                np.abs(sh) > OPENING_RANGE[1] - np.abs(np.clip(o, *OPENING_RANGE)))), 2),
            tracking_gaps_filled=traj.meta.get("filled_tracking_gaps", {}).get(s, []))
    return out


# ======================================================================== arm targets
def arm_targets(traj, tcp0, i0, i1, scale=1.):
    """Per side, target poses for samples i0..i1-1: the robot's TCP at the start moved by the recorded hand's motion
    since sample i0. Position: p0 + scale * (p(t) - p(i0)). Orientation: the recorded rotation since i0 (in robot
    axes) applied to the start orientation."""
    out = {}
    for s in SIDES:
        p0 = np.asarray(tcp0[s]["position_m"], float)
        r0 = Rotation.from_quat(tcp0[s]["quaternion_xyzw"])
        rel = Rotation.from_quat(traj.quat[s][i0:i1]) * Rotation.from_quat(traj.quat[s][i0]).inv()
        out[s] = (p0 + scale * (traj.pos[s][i0:i1] - traj.pos[s][i0]), (rel * r0).as_quat())
    return out


def check_envelope(targets):
    """Refuse targets outside deploy's command envelope (with a margin) before anything moves."""
    problems = []
    for s, (p, _) in targets.items():
        if p[:, 2].min() < Z_ENVELOPE[0] or p[:, 2].max() > Z_ENVELOPE[1]:
            problems.append(f"{s} hand height {p[:, 2].min():.3f}..{p[:, 2].max():.3f} m is outside "
                            f"{Z_ENVELOPE[0]}..{Z_ENVELOPE[1]} m")
        if np.linalg.norm(p[:, :2], axis=1).max() > 3.9:
            problems.append(f"{s} hand target over 3.9 m from the base")
    return problems


# ======================================================================== the replay
class ReplayStopped(RuntimeError):
    pass


class Replayer:
    """Streams one trajectory window. `client`: a MaverClient (None = grippers only). `grippers`: {side: Gripper}
    already started (torque on), or {} (arms only)."""

    def __init__(self, traj, client=None, grippers=None, *, start_at=0., duration=None, scale=1.,
                 log_dir=None, arm_hz=ARM_HZ, say=print):
        self.traj, self.client, self.grippers = traj, client, dict(grippers or {})
        self.i0, self.i1 = traj.window(start_at, duration)
        self.scale, self.arm_hz, self.say = scale, arm_hz, say
        self.log_dir = Path(log_dir) if log_dir else None
        self.stop_event = threading.Event()
        self.reason = None
        self.t0 = None
        self.targets = None
        self.counts = dict(arm_sent=0, arm_rejected=0, gripper_ticks=0)
        self.max_gripper_gap_s = 0.
        self.arm_errors_m = {s: [] for s in SIDES}
        self._log = None
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- helpers
    def stop(self, reason):
        with self._lock:
            if self.reason is None:
                self.reason = reason
        self.stop_event.set()

    def index(self, now):
        k = self.i0 + int((now - self.t0) * self.traj.rate_hz)
        return min(max(k, self.i0), self.i1 - 1), k >= self.i1 - 1

    def _write(self, row):
        if self._log is not None:
            with self._lock:
                self._log.write(json.dumps(row) + "\n")

    @property
    def replay_s(self):
        return float(self.traj.t_replay[self.i1 - 1] - self.traj.t_replay[self.i0])

    # ---------------------------------------------------------------- preparation
    def plan_arms(self):
        """Read where the hands are now and compute every arm target; refuse if any is outside the envelope."""
        state = self.client.state()
        if state.get("fault"):
            raise ReplayStopped(f"arm session fault: {state['fault']}")
        if state.get("phase") != "running" or not state.get("tcp"):
            raise ReplayStopped(f"arm session not running (phase {state.get('phase')})")
        self.tcp0 = state["tcp"]
        self.targets = arm_targets(self.traj, self.tcp0, self.i0, self.i1, self.scale)
        problems = check_envelope(self.targets)
        if problems:
            raise ReplayStopped("; ".join(problems))
        return self.targets

    def grippers_to_start(self, timeout_s=60.):
        """Slow move (driver move_to, waits) to the first recorded opening/shear, before the clock starts."""
        for s, g in self.grippers.items():
            o, sh = float(self.traj.opening[s][self.i0]), float(self.traj.shear[s][self.i0])
            self.say(f"{g.name}: moving to the start opening {o:+.1f} deg, shear {sh:+.1f} deg")
            g.move_to(o, sh, timeout_s=timeout_s)

    # ---------------------------------------------------------------- threads
    def _gripper_loop(self):
        from_driver = _driver_module("driver")
        period = 1. / self.traj.rate_hz
        last = time.monotonic()
        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                self.max_gripper_gap_s = max(self.max_gripper_gap_s, now - last)
                last = now
                k, done = self.index(now)
                for s, g in self.grippers.items():
                    if g.state == from_driver.FAULT:
                        self.stop(f"{g.name} fault: {(g.fault_info or {}).get('reason')}")
                        return
                    g.set_target(float(self.traj.opening[s][k]), float(self.traj.shear[s][k]))
                self.counts["gripper_ticks"] += 1
                if done:
                    return
                time.sleep(max(0., period - (time.monotonic() - now)))
        except Exception as error:
            self.stop(f"gripper stream: {type(error).__name__}: {error}")
        finally:
            for g in self.grippers.values():
                try:
                    g.hold()                 # ACTIVE -> HOLDING: keeps the last target, no lease needed
                except Exception:
                    pass

    def _arm_loop(self):
        period = 1. / self.arm_hz
        consecutive = 0
        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                k, done = self.index(now)
                j = k - self.i0
                body = {s: dict(position_m=self.targets[s][0][j].tolist(),
                                quaternion_xyzw=self.targets[s][1][j].tolist()) for s in SIDES}
                row = dict(t=round(now - self.t0, 3), k=int(k), t_rec=round(float(self.traj.t_rec[k]), 3),
                           cmd={s: body[s]["position_m"] for s in SIDES})
                try:
                    measured = self.client.move_to(left=body["left"], right=body["right"], wait=False)
                    self.counts["arm_sent"] += 1
                    consecutive = 0
                    row["tcp"] = {s: measured[s]["position_m"] for s in SIDES}
                    for s in SIDES:
                        self.arm_errors_m[s].append(float(np.linalg.norm(
                            np.subtract(measured[s]["position_m"], body[s]["position_m"]))))
                except Exception as error:
                    self.counts["arm_rejected"] += 1
                    consecutive += 1
                    row["error"] = str(error)
                    text = str(error).lower()
                    if "fault" in text or "not reachable" in text or consecutive >= 3:
                        self.stop(f"arm session: {error}")
                for s, g in self.grippers.items():
                    jaw = g.measured_jaw()
                    if jaw is not None:
                        row.setdefault("grip", {})[s] = dict(cmd=[round(float(self.traj.opening[s][k]), 2),
                                                                  round(float(self.traj.shear[s][k]), 2)],
                                                             measured=[round(float(jaw[0]), 2), round(float(jaw[1]), 2)])
                self._write(row)
                if done:
                    return
                time.sleep(max(0., period - (time.monotonic() - now)))
        except Exception as error:
            self.stop(f"arm stream: {type(error).__name__}: {error}")

    def _grip_monitor_loop(self):
        """Grippers-only runs: the measured jaw at 10 Hz for the log (the arm loop does this otherwise)."""
        while not self.stop_event.is_set():
            now = time.monotonic()
            k, done = self.index(now)
            row = dict(t=round(now - self.t0, 3), k=int(k), t_rec=round(float(self.traj.t_rec[k]), 3), grip={})
            for s, g in self.grippers.items():
                jaw = g.measured_jaw()
                if jaw is not None:
                    row["grip"][s] = dict(cmd=[round(float(self.traj.opening[s][k]), 2),
                                               round(float(self.traj.shear[s][k]), 2)],
                                          measured=[round(float(jaw[0]), 2), round(float(jaw[1]), 2)])
            self._write(row)
            if done:
                return
            time.sleep(.1)

    # ---------------------------------------------------------------- run
    def run(self):
        """Blocking. Returns the summary dict (also written to final.json). Ctrl-C stops cleanly."""
        if self.client is None and not self.grippers:
            raise ValueError("nothing to replay: no arm session and no grippers")
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_dir / "replay.jsonl", "w")
        started = time.time()
        threads = []
        try:
            if self.client is not None and self.targets is None:
                self.plan_arms()
            if self.grippers:
                self.grippers_to_start()
            self.t0 = time.monotonic() + .1
            if self.grippers:
                threads.append(threading.Thread(target=self._gripper_loop, name="replay-grippers", daemon=True))
            if self.client is not None:
                threads.append(threading.Thread(target=self._arm_loop, name="replay-arms", daemon=True))
            elif self.grippers:
                threads.append(threading.Thread(target=self._grip_monitor_loop, name="replay-log", daemon=True))
            self.say(f"replay running: {self.replay_s / 60:.1f} min (recording "
                     f"{self.traj.t_rec[self.i0]:.1f}..{self.traj.t_rec[self.i1 - 1]:.1f} s). Ctrl-C stops.")
            for t in threads:
                t.start()
            next_note = time.monotonic() + 10.
            while any(t.is_alive() for t in threads):
                for t in threads:
                    t.join(timeout=.1)
                if self.stop_event.is_set():
                    break
                if time.monotonic() >= next_note:
                    k, _ = self.index(time.monotonic())
                    self.say(f"  {time.monotonic() - self.t0:6.0f} s / {self.replay_s:.0f} s "
                             f"(recording {self.traj.t_rec[k]:.1f} s)")
                    next_note += 10.
        except KeyboardInterrupt:
            self.stop("Ctrl-C")
        except Exception as error:
            self.stop(f"{type(error).__name__}: {error}")
        finally:
            self.stop_event.set()
            for t in threads:
                t.join(timeout=2.)
            if self.client is not None:
                try:
                    if self.reason is None:
                        self._settle_arms()
                    self.client.hold()
                except Exception as error:
                    self.reason = self.reason or f"arm hold failed: {error}"
            for g in self.grippers.values():
                try:
                    g.hold()
                except Exception:
                    pass
            summary = self.summary(started)
            if self._log is not None:
                self._log.close()
                (self.log_dir / "final.json").write_text(json.dumps(summary, indent=2))
        return summary

    def _settle_arms(self, timeout_s=5., tolerance_m=.01):
        """After the last target: give the arms up to 5 s to arrive before HOLD."""
        deadline = time.monotonic() + timeout_s
        final = {s: self.targets[s][0][-1] for s in SIDES}
        while time.monotonic() < deadline:
            tcp = self.client.tcp()
            if max(np.linalg.norm(np.subtract(tcp[s]["position_m"], final[s])) for s in SIDES) <= tolerance_m:
                return
            time.sleep(.1)

    def summary(self, started):
        errs = {s: _stats(v) for s, v in self.arm_errors_m.items() if v}
        return dict(status="ok" if self.reason is None else "stopped", reason=self.reason,
                    started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
                    wall_s=round(time.time() - started, 1), replay_s=round(self.replay_s, 1),
                    recording_s=[round(float(self.traj.t_rec[self.i0]), 2), round(float(self.traj.t_rec[self.i1 - 1]), 2)],
                    slowdown=self.traj.meta["slowdown"], scale=self.scale,
                    arms=self.client is not None, grippers=sorted(self.grippers),
                    counts=dict(self.counts), max_gripper_gap_s=round(self.max_gripper_gap_s, 4),
                    arm_command_vs_measured_m=errs,
                    note="arm error is target minus measured TCP while moving: the IK's speed limits make it lag")
