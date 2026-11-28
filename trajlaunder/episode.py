"""Stage 0 -- the canonical episode record, and ingest/normalize helpers.

Every source format (GenRobot shards, our own UMI recordings, synthetic test
cases) is decoded into an :class:`Episode` and nothing downstream knows or
cares where it came from. That is what lets the whole pipeline be developed and
validated against synthetic faults today and pointed at real GenRobot data the
moment a shard is available.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import se3


@dataclass
class Episode:
    """One demonstration: a timed sequence of TCP poses plus a gripper signal.

    Attributes
    ----------
    times : (N,) seconds, nominally monotonic -- faults may violate that, which
        is precisely what the causality gate exists to catch.
    poses : (N, 4, 4) SE(3) end-effector poses in the task frame.
    grip  : (N,) gripper opening width in metres.
    """

    episode_id: str
    times: np.ndarray
    poses: np.ndarray
    grip: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.times = np.asarray(self.times, dtype=float)
        self.poses = np.asarray(self.poses, dtype=float)
        self.grip = np.asarray(self.grip, dtype=float)

    def __len__(self) -> int:
        return len(self.times)

    @property
    def duration(self) -> float:
        if len(self) < 2:
            return 0.0
        return float(self.times[-1] - self.times[0])

    @property
    def positions(self) -> np.ndarray:
        """(N, 3) TCP translations."""
        return self.poses[:, :3, 3]

    @property
    def rotations(self) -> np.ndarray:
        """(N, 3, 3) TCP rotations."""
        return self.poses[:, :3, :3]

    def _meta_copy(self) -> dict:
        """Copy metadata so no list or array is shared between episodes.

        A shallow ``dict(meta)`` shares the fault-label list, so injecting a
        fault into a copy silently appended to the *original's* ground truth.
        """
        return {k: (v.copy() if isinstance(v, np.ndarray) else
                    list(v) if isinstance(v, list) else v)
                for k, v in self.meta.items()}

    def copy(self) -> "Episode":
        return Episode(self.episode_id, self.times.copy(), self.poses.copy(),
                       self.grip.copy(), self._meta_copy())

    def slice(self, i0: int, i1: int, suffix: str = "") -> "Episode":
        """Sub-episode ``[i0, i1)``. Used when a long gap forces a split."""
        return Episode(self.episode_id + suffix, self.times[i0:i1].copy(),
                       self.poses[i0:i1].copy(), self.grip[i0:i1].copy(),
                       self._meta_copy())

    # ------------------------------------------------------------------
    # Derived signals
    # ------------------------------------------------------------------

    def dt(self) -> np.ndarray:
        return np.diff(self.times)

    def nominal_rate(self) -> float:
        """Median sample rate in Hz; robust to gaps and glitches."""
        d = self.dt()
        d = d[np.isfinite(d) & (d > 0)]
        if len(d) == 0:
            return 0.0
        return float(1.0 / np.median(d))

    def speeds(self) -> np.ndarray:
        """(N-1,) Cartesian TCP speed, m/s."""
        dp, _ = se3.pose_deltas(self.poses)
        d = self.dt()
        safe = np.where(np.abs(d) < 1e-9, np.nan, d)
        return np.abs(dp / safe)

    def angular_speeds(self) -> np.ndarray:
        """(N-1,) angular speed, rad/s."""
        _, dr = se3.pose_deltas(self.poses)
        d = self.dt()
        safe = np.where(np.abs(d) < 1e-9, np.nan, d)
        return np.abs(dr / safe)


# ----------------------------------------------------------------------
# Ingest / normalize
# ----------------------------------------------------------------------

def normalize(ep: Episode, target_rate: float = 60.0,
              frame_transform: np.ndarray | None = None,
              log_resample: bool = True) -> Episode:
    """Resample onto a uniform time base and optionally change frames.

    ``frame_transform`` is the fixed UMI-gripper-tip -> robot-TCP transform.
    Applied on the right (a tool offset), not the left.

    Non-monotonic timestamps are *not* silently sorted here. Sorting would
    destroy the evidence the causality gate needs, so we only sanitize enough
    to make resampling well-defined, and record what we saw.
    """
    if len(ep) < 2:
        return ep.copy()

    t = ep.times
    # Strictly increasing mask, keeping the first occurrence of each advance.
    keep = np.ones(len(t), dtype=bool)
    last = -np.inf
    for i, ti in enumerate(t):
        if not np.isfinite(ti) or ti <= last:
            keep[i] = False
        else:
            last = ti
    n_dropped = int((~keep).sum())

    t_clean = t[keep]
    poses_clean = ep.poses[keep]
    grip_clean = ep.grip[keep]

    if len(t_clean) < 2:
        return ep.copy()

    n_new = max(int(round((t_clean[-1] - t_clean[0]) * target_rate)) + 1, 2)
    t_new = t_clean[0] + np.arange(n_new) / target_rate

    poses_new = se3.resample_poses(t_clean, poses_clean, t_new)
    grip_new = np.interp(t_new, t_clean, grip_clean)

    if frame_transform is not None:
        poses_new = np.array([T @ frame_transform for T in poses_new])

    meta = ep._meta_copy()
    meta["normalize_dropped_samples"] = n_dropped
    meta["normalize_target_rate"] = target_rate
    # Resampling is a repair, not bookkeeping, when the input clock was
    # irregular: it is what fixes a jittery sample clock (the real DAS rig's
    # frame intervals span 23-45 ms). Record it so provenance says so.
    d = np.diff(t_clean)
    if (log_resample and len(d)
            and np.max(np.abs(d - np.median(d))) > 0.2 * np.median(d)):
        meta.setdefault("repairs", []).append(
            {"action": "resample_uniform_clock",
             "jitter": float(np.max(np.abs(d - np.median(d))) / np.median(d))})
    return Episode(ep.episode_id, t_new, poses_new, grip_new, meta)
