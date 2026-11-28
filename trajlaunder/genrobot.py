"""Stage 0 for real data: GenRobot MCAP recordings -> Episode.

Verified against real files on 2026-11-28 (``Das_sample_mcap_data`` and
``Gen-EgoData``, both ungated). Each recording is an MCAP container of Foxglove
protobuf messages. The pipeline needs one stream:

    /robot0/vio/eef_pose   foxglove.PoseInFrame, frame "world", ~30 Hz

    pose.position {x, y, z}           metres
    pose.orientation {x, y, z, w}     unit quaternion
    header.timestamp                  ns since epoch
    header.sequence_num               frame counter (absent on some recordings)

Everything else -- up to six compressed camera streams, IMU, tactile -- is
skipped without being decoded, which is what keeps per-episode cost small.

Two differences from the synthetic data the pipeline was developed on, both
handled explicitly rather than papered over:

* **No gripper-width channel.** Neither sample carries one. A channel that does
  not exist is not a broken channel, so the episode is marked
  ``meta['has_gripper'] = False`` and the gripper-dependent gates (range, rate,
  NaN, and the causality check that correlates the gripper against motion)
  report "not available" instead of failing.
* **No task/object frame.** There is no equivalent of ``meta['T_task']``, so
  retargeting falls back to the reachability-maximizing placement search.
* **Rig-specific tool frames.** The recorded end-effector frame convention
  differs between rigs; see ``RIG_TOOL_CORRECTION``.
"""

from __future__ import annotations

import os

import numpy as np

from . import se3
from .episode import Episode

POSE_TOPIC = "/robot0/vio/eef_pose"
INFO_TOPIC = "/robot0/sim/robot_info"

# Per-rig correction from the recorded end-effector frame to our TCP frame
# (tool z = approach direction), applied on the right: T_tcp = T_rec @ C.
#
# These are INFERRED FROM THE DATA, not taken from rig documentation, and must
# be confirmed against GenRobot's calibration before hardware use:
#   * "data_collector" (DAS handheld rig): the recorded frame is a
#     gravity-aligned IMU-style body frame -- its z axis points straight up
#     (0.99) for the whole demo while its x axis points consistently forward
#     (0.99). Approach = body x, so rotate +90 deg about y (new z := old x).
#     Without this, retargeting asked the arm to push *upward* throughout and
#     no waypoint was reachable.
#   * "das_ego" (head/body-mounted rig): z already points forward (camera
#     convention, 0.88 forward / 0.47 up), consistent with our TCP. Identity.
# Unknown rigs get identity and a warning in meta.
_RY90 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
RIG_TOOL_CORRECTION = {
    "data_collector": _RY90,
    "das_ego": np.eye(3),
}


def quat_to_R(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_mcap(path: str, topic: str = POSE_TOPIC) -> Episode:
    """Decode the end-effector pose stream of one recording."""
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    times, poses, seqs = [], [], []
    expect_hz = None
    rig = None
    with open(path, "rb") as fh:
        reader = make_reader(fh, decoder_factories=[DecoderFactory()])
        for _, _, msg, dec in reader.iter_decoded_messages(topics=[INFO_TOPIC]):
            rig = dec.robot_name
            break
    with open(path, "rb") as fh:
        reader = make_reader(fh, decoder_factories=[DecoderFactory()])
        for _, _, msg, dec in reader.iter_decoded_messages(topics=[topic]):
            p, q = dec.pose.position, dec.pose.orientation
            T = se3.make_T(quat_to_R(q.x, q.y, q.z, q.w),
                           np.array([p.x, p.y, p.z]))
            # The header timestamp is the sensor time; fall back to the MCAP
            # log time only if a recording left it unset.
            ts = dec.header.timestamp or msg.log_time
            times.append(ts)
            poses.append(T)
            seqs.append(dec.header.sequence_num)
            expect_hz = expect_hz or dec.header.expect_hz

    C = RIG_TOOL_CORRECTION.get(rig)
    poses = [se3.make_T(T[:3, :3] @ (C if C is not None else np.eye(3)),
                        T[:3, 3]) for T in poses]

    t = np.asarray(times, dtype=np.int64)
    rel = (t - t[0]).astype(float) * 1e-9 if len(t) else np.zeros(0)
    seq = np.asarray(seqs, dtype=np.int64)
    meta = {
        "source": "genrobot_mcap",
        "file": os.path.basename(path),
        "expect_hz": float(expect_hz or 0.0),
        "has_gripper": False,
        "rig": rig,
        "tool_correction": "inferred" if rig in RIG_TOOL_CORRECTION
        else "UNKNOWN RIG -- identity used, verify frame convention",
        "faults": [],
        "label": "real",
    }
    # Dropped frames are visible directly in the sequence counter, which is
    # better evidence than inferring them from timestamp gaps.
    if seq.any():
        d = np.diff(seq)
        meta["seq_dropped_frames"] = int(np.sum(np.clip(d - 1, 0, None)))
        meta["seq_backwards"] = int(np.sum(d <= 0))
    grip = np.full(len(rel), np.nan)
    return Episode(os.path.splitext(os.path.basename(path))[0], rel,
                   np.asarray(poses), grip, meta)
