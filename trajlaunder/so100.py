"""Stage 0 for the public LeRobot dataset ``jakmilller/jenga-v2`` (SO-100 arm).

Dataset (verified 2026-11-29 from the downloaded tabular files)
---------------------------------------------------------------
* LeRobot ``codebase_version`` v2.1, recorded with **phosphobot** (README tags
  ``phosphobot``, ``so100``; columns named ``motor_1..motor_6``), 61 episodes,
  18 607 frames, 30 fps, single task "push brown wooden block without tipping
  tower". Columns: ``action`` (6,), ``observation.state`` (6,), ``timestamp``,
  ``frame_index``, ``episode_index``, ``index``, ``task_index``. Three 320x240
  videos per episode exist on the hub; they are never downloaded.
* **Units are radians**, already in the URDF joint convention used by
  phosphobot (``phosphobot/resources/urdf/so-100/urdf/so-100.urdf``). Evidence:
  over all 18 607 frames the state ranges are
  motor_1 [-0.275, 0.264], motor_2 [-1.571, 1.231], motor_3 [-0.347, 1.400],
  motor_4 [-1.636, 1.610], motor_5 [-0.344, 0.195], motor_6 [-0.144, 1.500].
  The saturations coincide *exactly* with that URDF's limits
  (Pitch lower -1.5708, Elbow upper 1.4, Jaw upper 1.5), which is what
  phosphobot produces since it clips to the URDF limits. Values are far too
  small for servo ticks (0..4096) or degrees.
* phosphobot's calibration defines rad = 0 for every joint at its
  "position 1" (the simulated URDF all-zeros pose) and the motor signs from a
  +/-pi/2 "position 2" pose, so dataset value == URDF joint angle (no extra
  sign or offset). Joint order motor_1..6 = Rotation (pan), Pitch (shoulder
  lift), Elbow, Wrist_Pitch, Wrist_Roll, Jaw (gripper) -- phosphobot's
  ``SERVO_IDS = [1..6]`` = shoulder_pan, shoulder_lift, elbow_flex,
  wrist_flex, wrist_roll, gripper, matching the URDF chain order.
* ``action[t] == observation.state[t+1]`` bit-exactly in every episode checked
  (phosphobot stores the next measured state as the action), so action carries
  no independent information; we use ``observation.state``.

Kinematics
----------
Joint origins/axes below are copied verbatim from the phosphobot SO-100 URDF
(SolidWorks export; the same numbers appear in mujoco_menagerie
``trs_so_arm100`` but menagerie re-zeros Pitch/Elbow/Wrist by +/-90 deg, so it
must NOT be used with these joint values). URDF joint transform:
``T = Trans(xyz) Rz(yaw) Ry(pitch) Rx(roll) Rot(axis, q)``.

Validation of the mapping (see ``tests/test_so100.py``):
* The rest pose that starts/ends every episode,
  q = [0.06, -1.571, 1.379, 1.498, -0.01, -0.11], puts the fixed-jaw tip at
  about (0.10, 0.00, 0.02) m in the output base frame: folded arm, tip 2 cm
  above the table, 10 cm in front of the pan axis (the base plate ends 2.6 cm
  in front of it) -- i.e. the familiar SO-100 "sleep" pose (phosphobot's own
  SLEEP_POSITION is [-0.09, -1.66, 1.47, 0.58, ...]).
* q = 0 is the arm stretched horizontally forward at 0.24 m height, as in
  phosphobot's calibration position 1.
* During the task the tool sits 0.30-0.39 m in front of the base at
  0.07-0.20 m height (a Jenga tower's block levels), with the gripper opened
  to 1.5 rad.
* Jaw: 0 rad = closed (tip gap ~5 mm by mesh extremes), 1.5 rad -> ~0.116 m
  tip gap, consistent with the SO-100's wide-opening jaw.

Frames
------
* Output **base frame** ("so100_base"): origin on the table plane (the
  bottom of the base mesh, URDF z = 0) directly below the pan axis; +x =
  forward (the direction the arm reaches at pan = 0, URDF -y), +z = up,
  +y = left. ``p_base = R_BU @ (p_urdf - [0, -0.0452, 0])``.
* **TCP**: midpoint between the fixed-jaw tip and the moving-jaw tip *with the
  jaw closed* (q6 = 0), a fixed offset in the Fixed_Jaw link frame
  (``TCP_IN_FIXED_JAW``). Tip points were measured as the extreme
  (approach-most) vertices of phosphobot's ``Fixed_Jaw.STL`` /
  ``Moving Jaw.STL`` meshes: fixed tip (0.0103, -0.1046, 0), moving tip
  (-0.0098, -0.0804, 0) in their link frames. A fixed TCP is used (rather
  than the instantaneous midpoint) because in this task the gripper is opened
  wide while pushing; the open-jaw midpoint would swing ~6 cm with the jaw
  and is not a contact point. The closed-jaw midpoint lies ~3 mm from the
  fixed-jaw tip, which is the most likely contact surface -- an ASSUMPTION
  (no force or video data are used).
* TCP orientation: z = approach (wrist -> jaw tips, Fixed_Jaw -y),
  x = Fixed_Jaw x (jaw opening direction), y = z cross x.
* ``grip``: distance in metres between the two jaw tips as a function of
  the jaw angle (geometric, from the same mesh tip points; ~5 mm when closed
  because mesh extremes do not coincide). ``meta['grip_units'] = 'm'``.
"""

from __future__ import annotations

import glob
import json
import os
import urllib.request

import numpy as np

from .episode import Episode

REPO = "jakmilller/jenga-v2"
HF_API = f"https://huggingface.co/api/datasets/{REPO}"
HF_RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
DEFAULT_ROOT = "data/jenga_v2"

JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]

# (origin xyz, origin rpy, axis) per joint, phosphobot so-100.urdf.
URDF_JOINTS = [
    ((0.0, -0.0452, 0.0165), (1.5708, 0.0, 0.0), (0, 1, 0)),
    ((0.0, 0.1025, 0.0306), (0.0, 0.0, 0.0), (1, 0, 0)),
    ((0.0, 0.11257, 0.028), (0.0, 0.0, 0.0), (1, 0, 0)),
    ((0.0, 0.0052, 0.1349), (-1.6, 0.0, 0.0), (1, 0, 0)),
    ((0.0, -0.0601, 0.0), (0.0, -3.14, 0.0), (0, 1, 0)),
    ((-0.0202, -0.0244, 0.0), (3.1416, 0.0, 3.35), (0, 0, 1)),
]
JOINT_LIMITS = np.array([[-1.6, 1.6], [-1.5708, 1.5708], [-1.6, 1.4],
                         [-1.67, 1.67], [-3.14, 3.14], [-0.21, 1.5]])

FIXED_TIP = np.array([0.0103, -0.1046, 0.0])    # in Fixed_Jaw frame
MOVING_TIP = np.array([-0.0098, -0.0804, 0.0])  # in Moving Jaw frame

# URDF base -> output base frame (x fwd, y left, z up, origin under pan axis)
R_BU = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
O_BU = np.array([0.0, -0.0452, 0.0])
T_BU = np.eye(4)
T_BU[:3, :3] = R_BU
T_BU[:3, 3] = -R_BU @ O_BU

# Fixed_Jaw frame -> TCP frame rotation: columns = TCP axes in Fixed_Jaw.
R_FJ_TCP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p), np.sin(p),
                              np.cos(y), np.sin(y))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _axis_angle(axis, q):
    """Batched Rodrigues: (N,) angles -> (N,3,3)."""
    a = np.asarray(axis, float)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    q = np.asarray(q, float)[:, None, None]
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * (K @ K)


_JOINT_STATIC = []
for _xyz, _r, _ax in URDF_JOINTS:
    _T = np.eye(4)
    _T[:3, :3] = _rpy(*_r)
    _T[:3, 3] = _xyz
    _JOINT_STATIC.append((_T, _ax))


def link_frames(q: np.ndarray) -> list[np.ndarray]:
    """Child-link frames of all 6 joints in the URDF base frame.

    q : (6,) or (N,6) radians. Returns 6 arrays of shape (N,4,4).
    """
    q = np.atleast_2d(np.asarray(q, float))
    n = len(q)
    T = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    out = []
    for j, (Ts, ax) in enumerate(_JOINT_STATIC):
        A = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        A[:, :3, :3] = _axis_angle(ax, q[:, j])
        T = T @ Ts @ A
        out.append(T)
    return out


def _moving_tip_in_fixed_jaw(jaw: np.ndarray) -> np.ndarray:
    Ts, ax = _JOINT_STATIC[5]
    A = np.broadcast_to(np.eye(4), (len(jaw), 4, 4)).copy()
    A[:, :3, :3] = _axis_angle(ax, jaw)
    T = Ts @ A
    return T[:, :3, :3] @ MOVING_TIP + T[:, :3, 3]


TCP_IN_FIXED_JAW = 0.5 * (FIXED_TIP + _moving_tip_in_fixed_jaw(np.zeros(1))[0])


def gripper_gap(jaw) -> np.ndarray:
    """Jaw-tip separation (m) for jaw angle(s) in rad."""
    jaw = np.atleast_1d(np.asarray(jaw, float))
    return np.linalg.norm(_moving_tip_in_fixed_jaw(jaw) - FIXED_TIP, axis=1)


def fk_tcp(q: np.ndarray) -> np.ndarray:
    """TCP pose(s) in the output base frame. q (6,) or (N,6) -> (N,4,4)."""
    fj = link_frames(q)[4]
    T_tcp = np.broadcast_to(np.eye(4), fj.shape).copy()
    T_tcp[:, :3, :3] = fj[:, :3, :3] @ R_FJ_TCP
    T_tcp[:, :3, 3] = fj[:, :3, :3] @ TCP_IN_FIXED_JAW + fj[:, :3, 3]
    return T_BU @ T_tcp


# ----------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------

def download(root: str = DEFAULT_ROOT, force: bool = False) -> list[str]:
    """Fetch only meta/* and data/**/*.parquet (never videos)."""
    with urllib.request.urlopen(HF_API, timeout=60) as r:
        sib = json.load(r)["siblings"]
    files = [s["rfilename"] for s in sib
             if (s["rfilename"].startswith("meta/")
                 or (s["rfilename"].startswith("data/")
                     and s["rfilename"].endswith(".parquet"))
                 or s["rfilename"] == "README.md")]
    got = []
    for f in files:
        dst = os.path.join(root, f)
        if os.path.exists(dst) and not force:
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        urllib.request.urlretrieve(HF_RESOLVE + f, dst)
        got.append(f)
    return got


def have_data(root: str = DEFAULT_ROOT) -> bool:
    return (os.path.exists(os.path.join(root, "meta", "info.json"))
            and bool(glob.glob(os.path.join(root, "data", "*", "*.parquet"))))


# ----------------------------------------------------------------------
# Push segmentation
# ----------------------------------------------------------------------

def _smooth(P: np.ndarray, win: int = 15) -> np.ndarray:
    from scipy.signal import savgol_filter
    win = min(win, len(P) if len(P) % 2 else len(P) - 1)
    if win < 5:
        return np.asarray(P, float).copy()
    return savgol_filter(P, win, 2, axis=0, mode="interp")


def _longest_run(mask: np.ndarray) -> tuple[int, int] | None:
    """[i0, i1) of the longest True run, or None."""
    best, i, n = None, 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if best is None or j - i > best[1] - best[0]:
                best = (i, j)
            i = j
        else:
            i += 1
    return best


def engaged_window(P: np.ndarray, grip: np.ndarray | None = None
                   ) -> tuple[int, int, str]:
    """Frames during which the tool is out at the tower.

    In this dataset the operator opens the jaw wide (1.5 rad) after the
    approach and closes it again before returning to rest, so the longest
    run with the gap above half its maximum brackets the interaction. Fall
    back to "reach > rest reach + 10 cm" if the gripper never opens.
    """
    if grip is not None and np.nanmax(grip) - np.nanmin(grip) > 0.03:
        thr = 0.5 * (np.nanmax(grip) + np.nanmin(grip))
        run = _longest_run(grip > thr)
        if run and run[1] - run[0] > 10:
            return run[0], run[1], "gripper_open"
    reach = np.linalg.norm(P[:, :2], axis=1)
    run = _longest_run(reach > reach[0] + 0.10)
    if run:
        return run[0], run[1], "reach"
    return 0, len(P), "all"


def _knee(y: np.ndarray) -> int:
    """Index of the best continuous two-piece linear fit breakpoint."""
    n = len(y)
    x = np.arange(n, dtype=float)
    best, kbest = np.inf, n // 2
    for k in range(3, n - 3):
        A = np.c_[np.ones(n), x, np.maximum(0.0, x - k)]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ coef
        sse = float(r @ r)
        if sse < best and coef[2] < 0:  # slope decreases after the knee
            best, kbest = sse, k
    return kbest


def segment_push(P: np.ndarray, fps: float, grip: np.ndarray | None = None,
                 back_tol: float = 0.005, settle_speed: float = 0.06,
                 settle_time: float = 0.3, min_depth: float = 0.010) -> dict:
    """Find the slow forward advance into the tower.

    Heuristic (no force/vision data used):

    1. Push end ``e`` = maximum horizontal reach (distance from the pan
       axis) of the 0.5 s-smoothed TCP inside the engaged window (see
       :func:`engaged_window`) -- the tower is in front of the arm, so the
       deepest point of the push is the farthest one.
    2. Approach arrival ``a``: starting from the first frame where reach
       exceeds the rest reach + 10 cm (certainly on the fast approach ramp),
       the first frame after which the 0.5 s-smoothed reach rate stays below
       ``settle_speed`` for ``settle_time`` s. The approach runs at
       0.1-0.4 m/s; the push creeps at ~0.01-0.04 m/s median with short
       teleop bursts. ``a`` is clamped to the engaged-window start.
    3. With ``u`` the horizontal unit chord ``a -> e`` and progress
       ``d = (p - p_e) . u``, find the last frame in ``[a, e]`` whose
       progress is within ``back_tol`` of the running minimum (after it the
       tool only advances; pauses, jitter and back-offs that do not retreat
       behind earlier positions are allowed); push start ``s`` = the
       rearmost point (argmin d) up to that frame. ``u`` is re-estimated from ``s`` three times.

    "Push start" is therefore the end of the approach / start of the
    sustained advance; block contact happens somewhere in its first
    centimetres and cannot be pinned down without force or video.
    """
    P = np.asarray(P, float)
    n = len(P)
    w0, w1, wsrc = engaged_window(P, grip)
    Ps = _smooth(P)
    reach = np.linalg.norm(Ps[:, :2], axis=1)
    e = w0 + int(np.argmax(reach[w0:w1]))
    res = {"found": False, "i_start": w0, "i_end": e, "window": (w0, w1),
           "window_source": wsrc}
    rate = np.gradient(reach) * fps
    out = np.nonzero(reach[:e + 1] > reach[0] + 0.10)[0]
    i_out = int(out[0]) if len(out) else 0
    k = max(1, int(round(settle_time * fps)))
    a = i_out
    slow = rate[i_out:e + 1] < settle_speed
    for i in range(len(slow)):
        if slow[i:i + k].all():
            a = i_out + i
            break
    # The operator opens the jaw only once out at the tower, so the push
    # cannot start before the engaged window either.
    a = max(a, w0)
    if e - a < 3:
        return res
    s = a
    u = Ps[e, :2] - Ps[a, :2]
    for _ in range(3):
        if np.linalg.norm(u) < 1e-6:
            return res
        u = u / np.linalg.norm(u)
        d = (Ps[a:e + 1, :2] - Ps[e, :2]) @ u
        runmin = np.minimum.accumulate(d)
        last = int(np.nonzero(d <= runmin + back_tol)[0][-1])
        s = a + int(np.argmin(d[:last + 1]))  # rearmost point before launch
        s = min(s, e - 2)
        u = Ps[e, :2] - Ps[s, :2]
    res["approach_end"] = int(a)
    chord = Ps[e] - Ps[s]
    depth = float(np.linalg.norm(chord))
    u3 = chord / max(depth, 1e-12)
    uh = np.r_[u / np.linalg.norm(u), 0.0]
    seg = Ps[s:e + 1]
    path = float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1)))
    along = (seg - seg[0]) @ u3
    lateral = (seg - seg[0]) - along[:, None] * u3
    dur = (e - s) / fps
    vel = np.gradient(along) * fps if len(along) > 1 else np.zeros(1)
    dpr = np.diff(along)
    mono = float(dpr[dpr > 0].sum() / max(np.abs(dpr).sum(), 1e-12))
    # Secondary contact estimate: most profiles show a quicker first part
    # (finishing the approach to the block face) and then a slow creep; the
    # knee between them is a plausible contact instant.
    kn = _knee(along) if len(along) > 8 else 0
    res.update({
        "knee_idx": int(s + kn),
        "depth_after_knee_m": float(along[-1] - along[kn]),
        "speed_before_knee": float(along[kn] / max(kn / fps, 1e-9)),
        "speed_after_knee": float((along[-1] - along[kn])
                                  / max((len(along) - 1 - kn) / fps, 1e-9)),
    })
    res.update({
        "found": depth >= min_depth,
        "i_start": int(s), "i_end": int(e),
        "push_dir": u3, "push_dir_horizontal": uh,
        "push_depth_m": depth,
        "push_depth_horizontal_m": float(np.linalg.norm(chord[:2])),
        "push_dz_m": float(chord[2]),
        "push_duration_s": float(dur),
        "push_speed_mean": float(depth / dur) if dur > 0 else float("nan"),
        "push_speed_median": float(np.median(vel)),
        "push_speed_p90": float(np.percentile(vel, 90)),
        # chord / smoothed path length; deflated by teleop jitter, so the
        # monotonicity (forward / total progress along u) is the better
        # "is this one clean advance" measure.
        "straightness": float(depth / path) if path > 0 else float("nan"),
        "monotonicity": mono,
        "lateral_rms_m": float(np.sqrt(np.mean(np.sum(lateral ** 2, 1)))),
    })
    return res


# ----------------------------------------------------------------------
# Loader
# ----------------------------------------------------------------------

def _read_parquet(path: str) -> tuple:
    import pandas as pd
    df = pd.read_parquet(path)
    q = np.stack(df["observation.state"].to_numpy()).astype(float)
    qa = np.stack(df["action"].to_numpy()).astype(float)
    t = df["timestamp"].to_numpy(dtype=float)
    return df, q, qa, t


def load_jenga_v2(root: str = DEFAULT_ROOT,
                  download_if_missing: bool = False) -> list[Episode]:
    """Load every episode as an :class:`Episode` of SO-100 TCP poses.

    Poses are in the SO-100 base frame (see module docstring); no Jenga tower
    frame is applied. ``meta`` carries the push geometry so downstream code
    can anchor the push onto a target block face:

    * ``push_segment`` / ``push_start_idx`` / ``push_end_idx`` -- slow
      advance from approach arrival to deepest reach (``segment_push``).
    * ``push_dir`` (3-D unit chord, base frame), ``push_dir_horizontal``,
      ``push_depth_m``, ``push_speed_mps`` (depth / duration).
    * ``contact_pose`` -- TCP pose (4x4) at push start (upper bound on the
      contact instant); ``knee_idx`` / ``knee_pose`` /
      ``push_depth_after_knee_m`` -- alternative contact estimate at the
      fast-to-slow knee of the advance (lower bound on insertion depth).
    * ``flags`` -- heuristics for odd episodes.
    """
    if not have_data(root):
        if not download_if_missing:
            raise FileNotFoundError(f"jenga-v2 data not found under {root}")
        download(root)
    with open(os.path.join(root, "meta", "info.json")) as fh:
        info = json.load(fh)
    fps = float(info["fps"])
    tasks = {}
    tp = os.path.join(root, "meta", "tasks.jsonl")
    if os.path.exists(tp):
        for line in open(tp):
            if line.strip():
                d = json.loads(line)
                tasks[d["task_index"]] = d["task"]

    eps = []
    for path in sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet"))):
        df, q, qa, t = _read_parquet(path)
        idx = int(df["episode_index"].iloc[0])
        poses = fk_tcp(q)
        grip = gripper_gap(q[:, 5])
        P = poses[:, :3, 3]
        seg = segment_push(P, fps, grip)
        # Same segmentation on the action stream, for comparison.
        seg_a = segment_push(fk_tcp(qa)[:, :3, 3], fps,
                             gripper_gap(qa[:, 5]))
        path_len = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        flags = []
        if not seg["found"]:
            flags.append("no_push_found")
        else:
            if seg["push_depth_m"] < 0.03:
                flags.append("shallow_push")
            if seg["monotonicity"] < 0.6:
                flags.append("back_and_forth_push")
            if seg["lateral_rms_m"] > 0.025:
                flags.append("large_lateral_motion")
            if abs(seg["push_dir"][2]) > 0.5:
                flags.append("push_mostly_vertical")
            if seg["i_end"] > len(P) - 5:
                flags.append("push_ends_at_episode_end")
        at_limit = np.any(np.isclose(q[:, :, None], JOINT_LIMITS[None],
                                     atol=1e-3), axis=2)
        meta = {
            "source": f"hf:{REPO}",
            "file": os.path.relpath(path, root),
            "episode_index": idx,
            "robot": "so100",
            "frame": "so100_base",
            "fps": fps,
            "task": tasks.get(int(df["task_index"].iloc[0]), ""),
            "has_gripper": True,
            "grip_units": "m",
            "grip_note": "jaw-tip gap from URDF+mesh tip points; ~5 mm closed",
            "joint_names": JOINT_NAMES,
            "q": q,
            "tcp_in_fixed_jaw": TCP_IN_FIXED_JAW.copy(),
            "path_length_m": path_len,
            "workspace_min": P.min(0), "workspace_max": P.max(0),
            "push_found": bool(seg["found"]),
            "push_start_idx": int(seg["i_start"]),
            "push_end_idx": int(seg["i_end"]),
            "push_segment": (int(seg["i_start"]), int(seg["i_end"])),
            "push_dir": seg.get("push_dir"),
            "push_dir_horizontal": seg.get("push_dir_horizontal"),
            "push_dz_m": seg.get("push_dz_m"),
            "engaged_window": seg["window"],
            "engaged_window_source": seg["window_source"],
            "push_depth_m": seg.get("push_depth_m"),
            "push_speed_mps": seg.get("push_speed_mean"),
            "push_speed_median_mps": seg.get("push_speed_median"),
            "push_duration_s": seg.get("push_duration_s"),
            "push_straightness": seg.get("straightness"),
            "push_monotonicity": seg.get("monotonicity"),
            "approach_end_idx": seg.get("approach_end"),
            "push_lateral_rms_m": seg.get("lateral_rms_m"),
            "contact_pose": poses[seg["i_start"]].copy(),
            "knee_idx": seg.get("knee_idx"),
            "knee_pose": poses[seg.get("knee_idx", seg["i_start"])].copy(),
            "push_depth_after_knee_m": seg.get("depth_after_knee_m"),
            "push_speed_before_knee_mps": seg.get("speed_before_knee"),
            "push_speed_after_knee_mps": seg.get("speed_after_knee"),
            "push_end_pose": poses[seg["i_end"]].copy(),
            "push_action": {k: seg_a.get(k) for k in
                            ("i_start", "i_end", "push_dir", "push_depth_m",
                             "push_speed_mean")},
            "push_frames_at_joint_limit": int(np.any(
                at_limit[seg["i_start"]:seg["i_end"] + 1, :5], 1).sum()),
            "flags": flags,
            "faults": [],
            "label": "real",
        }
        eps.append(Episode(f"jenga_v2_{idx:03d}", t - t[0], poses, grip, meta))
    eps.sort(key=lambda e: e.meta["episode_index"])
    # Dataset-level outlier check on push heading (horizontal).
    H = np.array([e.meta["push_dir_horizontal"] for e in eps
                  if e.meta["push_found"]])
    if len(H):
        ref = np.median(np.arctan2(H[:, 1], H[:, 0]))
        for e in eps:
            if not e.meta["push_found"]:
                continue
            h = e.meta["push_dir_horizontal"]
            dev = np.degrees(np.angle(np.exp(1j * (np.arctan2(h[1], h[0])
                                                    - ref))))
            e.meta["push_heading_dev_deg"] = float(dev)
            if abs(dev) > 35:
                e.meta["flags"].append("unusual_push_heading")
    return eps
