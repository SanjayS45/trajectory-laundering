"""Synthetic UMI demonstrations with injected, *labelled* faults.

Why synthetic data is the right development substrate, not a fallback:

The GenRobot corpus is 36.9 TB and ships no ground truth about which episodes
are bad. If we tune gate thresholds against it we are tuning against our own
guesses. Here we inject a known SLAM jump at a known index and then assert the
continuity gate fires -- which is the only way to claim a gate detects what it
says it detects. Real shards plug into the same :class:`Episode` interface and
are processed by exactly the same code.

Each fault records ground truth in ``ep.meta['faults']`` so the test suite and
the gate-validation report can score detection rates.
"""

from __future__ import annotations

import numpy as np

from . import se3
from .episode import Episode
from .tower import Block, Tower, grasp_pose

# Faults the pipeline is expected to be able to fix in place.
#
# Taxonomy note: a brief SLAM jump that snaps back is repairable -- it is an
# outlier *run*, and despiking plus interpolation recovers it honestly. A
# permanent relocalization drift is not, because every sample after the break
# is in a different frame and we have no way to know which frame is correct.
# Separating the two is what keeps the REPAIR/FATAL split defensible rather
# than arbitrary.
REPAIRABLE = {"spike", "tremor", "short_dropout", "overspeed", "out_of_reach",
              "gripper_nan", "slam_jump"}
# Faults that should cause outright rejection.
FATAL = {"slam_drift", "long_dropout", "nonmonotonic_time", "acausal_gripper",
         "gripper_out_of_range"}

GRIP_OPEN = 0.080
GRIP_CLOSED = 0.010
GRIP_MAX = 0.085


def _waypoint_times(segments):
    """Cumulative times from a list of (duration, pose, grip) segments."""
    t = [0.0]
    for dur, _, _ in segments[1:]:
        t.append(t[-1] + dur)
    return np.array(t)


def make_clean_demo(block: Block, tower: Tower, rate: float = 60.0,
                    episode_id: str = "demo",
                    rng: np.random.Generator | None = None) -> Episode:
    """A clean human-style block-extraction demonstration.

    Phases: standoff -> approach -> contact -> slow push -> dwell -> withdraw
    -> standoff. Interpolated with quintic min-jerk easing between waypoints,
    which is a decent model of how a human actually moves and gives the
    smoothness gates something realistic to score.
    """
    rng = rng or np.random.default_rng(0)

    T_standoff = grasp_pose(block, approach_offset=0.18)
    T_pre = grasp_pose(block, approach_offset=0.055)
    T_contact = grasp_pose(block, approach_offset=0.004)
    T_probe1 = grasp_pose(block, approach_offset=-0.012)   # 12 mm tentative
    T_pushed = grasp_pose(block, approach_offset=-0.042)   # 42 mm committed

    # Two probe cycles, which is what the risk-aware strategy in our original
    # proposal actually does: nudge the block, back off to see whether the
    # tower reacted, then commit. It also makes the gripper channel realistic.
    # A single open/close pair gives a cross-correlation nothing to lock onto,
    # so the causality gate cannot localize a lag; real UMI traces modulate the
    # gripper repeatedly through a manipulation and are far more informative.
    #
    # (duration to reach this waypoint, pose, gripper width)
    segments = [
        (0.0, T_standoff, GRIP_OPEN),
        (1.1, T_pre, GRIP_OPEN),
        (0.7, T_contact, GRIP_CLOSED),     # close onto the block face
        (0.8, T_probe1, GRIP_CLOSED),      # tentative nudge
        (0.3, T_probe1, GRIP_CLOSED),
        (0.6, T_pre, GRIP_OPEN),           # back off, release, observe
        (0.4, T_pre, GRIP_OPEN),
        (0.7, T_contact, GRIP_CLOSED),     # re-approach, close again
        (1.5, T_pushed, GRIP_CLOSED),      # commit to the full push
        (0.4, T_pushed, GRIP_CLOSED),
        (1.0, T_pre, GRIP_OPEN),
        (1.1, T_standoff, GRIP_OPEN),
    ]

    key_t = _waypoint_times(segments)
    total = float(key_t[-1])
    n = int(round(total * rate)) + 1
    times = np.arange(n) / rate

    poses = np.zeros((n, 4, 4))
    grip = np.zeros(n)

    for i, t in enumerate(times):
        k = int(np.clip(np.searchsorted(key_t, t, side="right") - 1,
                        0, len(segments) - 2))
        span = key_t[k + 1] - key_t[k]
        u = 0.0 if span <= 1e-9 else (t - key_t[k]) / span
        s = float(se3.min_jerk_scaling(np.clip(u, 0.0, 1.0)))
        poses[i] = se3.interp_T(segments[k][1], segments[k + 1][1], s)
        grip[i] = (1 - s) * segments[k][2] + s * segments[k + 1][2]

    # Mild hand tremor. Real demos are never perfectly smooth, and a pipeline
    # tuned on noiseless data would set thresholds far too tight.
    tremor = rng.normal(scale=0.0004, size=(n, 3))
    for i in range(n):
        poses[i][:3, 3] += tremor[i]

    # The task frame this demonstration was recorded against: the tower base.
    # A real UMI rig records it too (AR tag or object tracker on the tower),
    # and it is what lets the retargeter re-anchor a demo onto wherever the
    # tower actually is at execution time.
    T_task = se3.make_T(np.eye(3), np.array([tower.base_xy[0],
                                             tower.base_xy[1], tower.base_z]))
    meta = {
        "faults": [],
        "source": "synthetic",
        "block": (block.layer, block.slot),
        "rate": rate,
        "T_task": T_task,
    }
    return Episode(episode_id, times, poses, grip, meta)


# ----------------------------------------------------------------------
# Fault injection
# ----------------------------------------------------------------------

def _note(ep: Episode, kind: str, **kw):
    ep.meta.setdefault("faults", []).append({"kind": kind, **kw})


def inject_slam_jump(ep: Episode, rng, magnitude: float = 0.05,
                     width: int = 4) -> Episode:
    """A visual-SLAM relocalization jump: pose teleports and snaps back.

    The dominant UMI failure mode, and nearly invisible in a playback video --
    which is exactly why an automated continuity gate earns its keep.
    """
    ep = ep.copy()
    n = len(ep)
    i = int(rng.integers(int(0.2 * n), int(0.8 * n)))
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    for k in range(i, min(i + width, n)):
        ep.poses[k][:3, 3] += direction * magnitude
    _note(ep, "slam_jump", index=i, magnitude=magnitude, width=width)
    return ep


def inject_slam_drift(ep: Episode, rng, magnitude: float = 0.06) -> Episode:
    """A relocalization break with no snap-back: the frame shifts permanently.

    Fatal, and for a reason worth stating in the report: unlike a jump, there
    is no redundant information to repair from. Every sample after the break is
    expressed in a different frame, and nothing in the episode tells us which
    of the two frames the robot should believe.
    """
    ep = ep.copy()
    n = len(ep)
    i = int(rng.integers(int(0.3 * n), int(0.7 * n)))
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    for k in range(i, n):
        ep.poses[k][:3, 3] += direction * magnitude
    _note(ep, "slam_drift", index=i, magnitude=magnitude)
    return ep


def inject_spike(ep: Episode, rng, magnitude: float = 0.03) -> Episode:
    """Single-frame outlier. Repairable: despike then interpolate."""
    ep = ep.copy()
    n = len(ep)
    i = int(rng.integers(int(0.1 * n), int(0.9 * n)))
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    ep.poses[i][:3, 3] += direction * magnitude
    _note(ep, "spike", index=i, magnitude=magnitude)
    return ep


def inject_tremor(ep: Episode, rng, scale: float = 0.0035) -> Episode:
    """High-frequency jitter -- elevates jerk, degrades SPARC. Repairable."""
    ep = ep.copy()
    n = len(ep)
    freq = float(rng.uniform(8.0, 16.0))
    phase = rng.uniform(0, 2 * np.pi, size=3)
    for i in range(n):
        osc = scale * np.sin(2 * np.pi * freq * ep.times[i] + phase)
        ep.poses[i][:3, 3] += osc
    _note(ep, "tremor", scale=scale, freq=freq)
    return ep


def inject_dropout(ep: Episode, rng, n_frames: int = 6) -> Episode:
    """Remove a run of samples, leaving a hole in the timestamps.

    Short holes are bridged by interpolation; long ones force an episode split,
    because fabricating a second of robot motion is how you poison a dataset.
    """
    ep = ep.copy()
    n = len(ep)
    i = int(rng.integers(int(0.2 * n), int(0.7 * n)))
    j = min(i + n_frames, n - 1)
    keep = np.ones(n, dtype=bool)
    keep[i:j] = False
    out = Episode(ep.episode_id, ep.times[keep], ep.poses[keep],
                  ep.grip[keep], dict(ep.meta))
    kind = "short_dropout" if n_frames <= 8 else "long_dropout"
    _note(out, kind, index=i, n_frames=int(j - i))
    return out


def inject_nonmonotonic_time(ep: Episode, rng) -> Episode:
    """Timestamps go backwards -- a clock or muxing bug. Fatal."""
    ep = ep.copy()
    n = len(ep)
    i = int(rng.integers(int(0.2 * n), int(0.8 * n)))
    ep.times[i] = ep.times[max(i - 3, 0)] - 0.004
    _note(ep, "nonmonotonic_time", index=i)
    return ep


def inject_acausal_gripper(ep: Episode, rng, latency_s: float = 0.233) -> Episode:
    """Shift the gripper stream relative to the pose stream.

    This is the off-by-N action/observation misalignment that silently poisons
    anything trained on the data: the recorded gripper command no longer
    corresponds to the pose at the same index. Fatal -- we cannot know which
    stream is the correct one, so we cannot repair it.
    """
    # A stream misalignment is a *time* latency in the recording pipeline, so
    # the shift is fixed in seconds and converted at this episode's own rate.
    # Shifting a fixed number of samples instead was a modelling bug: on a
    # fast (time-compressed) demo it shrank a 233 ms latency to 52 ms, which
    # no real recording pipeline would do.
    ep = ep.copy()
    shift = max(int(round(latency_s * ep.nominal_rate())), 1)
    ep.grip = np.roll(ep.grip, shift)
    ep.grip[:shift] = ep.grip[shift] if len(ep.grip) > shift else GRIP_OPEN
    _note(ep, "acausal_gripper", shift=shift, latency_s=latency_s)
    return ep


def inject_gripper_nan(ep: Episode, rng, n_frames: int = 5) -> Episode:
    """Dropped gripper samples. Repairable by interpolation."""
    ep = ep.copy()
    n = len(ep)
    i = int(rng.integers(int(0.2 * n), int(0.8 * n)))
    ep.grip[i:i + n_frames] = np.nan
    _note(ep, "gripper_nan", index=i, n_frames=n_frames)
    return ep


def inject_gripper_out_of_range(ep: Episode, rng) -> Episode:
    """Physically impossible widths -- a miscalibrated or broken encoder."""
    ep = ep.copy()
    n = len(ep)
    i = int(rng.integers(int(0.2 * n), int(0.8 * n)))
    ep.grip[i:i + 8] = GRIP_MAX * 2.5
    _note(ep, "gripper_out_of_range", index=i)
    return ep


def inject_overspeed(ep: Episode, rng, factor: float = 4.5) -> Episode:
    """Compress the time base: a geometrically fine path, executed too fast.

    The single most valuable repairable fault. A smoothing-only pipeline throws
    these away; retiming recovers them, because the *path* was never the
    problem -- only the schedule was.
    """
    ep = ep.copy()
    ep.times = ep.times / factor
    _note(ep, "overspeed", factor=factor)
    return ep


def inject_out_of_reach(ep: Episode, rng, offset=(0.9, 0.5, 0.1)) -> Episode:
    """Translate the whole demo outside the arm's workspace.

    Repairable: the demonstration is perfectly good, it just happened in the
    wrong place relative to where the robot is bolted down. This is what the
    workspace-placement search in :mod:`trajlaunder.retarget` is for.
    """
    ep = ep.copy()
    off = np.asarray(offset, dtype=float)
    for i in range(len(ep)):
        ep.poses[i][:3, 3] += off
    # The demonstration genuinely happened elsewhere -- hand *and* tower -- so
    # the recorded task frame moves with it. That is what makes this fault
    # repairable: the demo is internally consistent, just registered to a
    # different place than the robot's tower.
    if "T_task" in ep.meta:
        T = np.array(ep.meta["T_task"], dtype=float).copy()
        T[:3, 3] += off
        ep.meta["T_task"] = T
    _note(ep, "out_of_reach", offset=tuple(off))
    return ep


INJECTORS = {
    "slam_jump": inject_slam_jump,
    "slam_drift": inject_slam_drift,
    "spike": inject_spike,
    "tremor": inject_tremor,
    "short_dropout": lambda ep, rng: inject_dropout(ep, rng, n_frames=6),
    "long_dropout": lambda ep, rng: inject_dropout(ep, rng, n_frames=45),
    "nonmonotonic_time": inject_nonmonotonic_time,
    "acausal_gripper": inject_acausal_gripper,
    "gripper_nan": inject_gripper_nan,
    "gripper_out_of_range": inject_gripper_out_of_range,
    "overspeed": inject_overspeed,
    "out_of_reach": inject_out_of_reach,
}


# Faults that describe the operator's motion itself, as opposed to faults
# the recording pipeline introduces afterwards. When an episode carries one of
# each, the motion fault must be applied first: compressing the time base
# *after* injecting a stream latency would shrink the latency too, which no
# real recording does.
MOTION_FAULTS = ("overspeed", "tremor", "out_of_reach")


def _fault_stage(kind: str) -> int:
    return 0 if kind in MOTION_FAULTS else 1


def make_corpus(n_episodes: int = 60, tower: Tower | None = None,
                seed: int = 0, clean_fraction: float = 0.35):
    """A mixed corpus standing in for a GenRobot shard.

    Roughly a third clean, the rest carrying one or two faults drawn from the
    catalogue above. The fault mix is deliberately weighted toward the failures
    that actually dominate real UMI data -- tracking jumps and over-speed --
    rather than being uniform.
    """
    tower = tower or Tower()
    rng = np.random.default_rng(seed)
    candidates = [b for b in tower.blocks()
                  if b.layer < tower.n_layers - 3 and b.layer >= 2]

    weights = {
        "slam_jump": 3.0, "overspeed": 3.0, "tremor": 2.5, "spike": 2.0,
        "short_dropout": 1.5, "out_of_reach": 1.5, "gripper_nan": 1.0,
        "long_dropout": 1.0, "acausal_gripper": 1.0, "slam_drift": 1.2,
        "nonmonotonic_time": 0.8, "gripper_out_of_range": 0.8,
    }
    kinds = list(weights)
    probs = np.array([weights[k] for k in kinds], dtype=float)
    probs /= probs.sum()

    episodes = []
    for i in range(n_episodes):
        block = candidates[int(rng.integers(len(candidates)))]
        ep = make_clean_demo(block, tower, episode_id=f"ep{i:04d}", rng=rng)
        if rng.random() > clean_fraction:
            n_faults = 1 if rng.random() < 0.75 else 2
            chosen = rng.choice(kinds, size=n_faults, replace=False, p=probs)
            # Apply in physical order: what the operator's hand did first,
            # then what the recording pipeline did to it.
            chosen = sorted((str(c) for c in chosen), key=_fault_stage)
            for kind in chosen:
                ep = INJECTORS[kind](ep, rng)
        episodes.append(ep)
    return episodes
