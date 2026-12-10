"""Stage 2 -- repair what can be repaired.

The governing judgement throughout is repair vs. split vs. reject, and the rule
is: repair only when the fix does not require inventing information. Every
repair applied is logged on the episode so the emitted dataset carries
provenance -- a consumer can always tell an untouched sample from a
reconstructed one.

Order matters and is fixed:
    split on gaps -> trim boundary transients -> despike -> gripper fill ->
    smooth -> retime
Despiking before smoothing keeps outliers from being smeared into their
neighbours; retiming last means it operates on the final geometric path.
"""

from __future__ import annotations

import numpy as np

from . import se3
from .episode import Episode, normalize
from .gates import Thresholds, continuity_floor, discontinuity_steps


def _log(ep: Episode, action: str, **kw):
    ep.meta.setdefault("repairs", []).append({"action": action, **kw})


# ----------------------------------------------------------------------
# Despiking
# ----------------------------------------------------------------------

def despike(ep: Episode, th: Thresholds | None = None,
            max_run: int = 8) -> Episode:
    """Replace isolated outlier frames by interpolation from good neighbours.

    Detection reuses the continuity gate's local robust z-score on per-step
    velocity, so a frame is flagged exactly when the gate would have
    complained about it. A step outlier at index i implicates frames i and i+1;
    we mark the frame that deviates from the local trend and bridge runs of up
    to ``max_run`` bad frames with SLERP + lerp from the nearest good frames.

    Longer runs are left alone: by then we would be fabricating motion.
    """
    th = th or Thresholds()
    ep = ep.copy()
    n = len(ep)
    if n < 6:
        return ep

    d_t = ep.dt()
    dp, _ = se3.pose_deltas(ep.poses)
    vel = np.nan_to_num(dp / np.where(np.abs(d_t) < 1e-9, np.nan, d_t),
                        nan=0.0, posinf=0.0)
    # Same statistic and floor as the continuity gate, so despiking repairs
    # exactly the frames the gate would have complained about -- no more, no
    # less. If the two disagreed we would either leave detected faults in place
    # or "repair" good motion.
    bad_steps = discontinuity_steps(vel, th, continuity_floor(vel, 5e-3))
    if len(bad_steps) == 0:
        return ep

    # A frame is bad if it sits between two outlier steps (an excursion) or
    # is the far end of a single outlier step whose neighbour is consistent.
    bad = np.zeros(n, dtype=bool)
    # Pair up outlier steps: frames strictly between an out-step and its
    # matching back-step are the displaced ones.
    steps = list(bad_steps)
    i = 0
    while i < len(steps):
        a = steps[i]
        if i + 1 < len(steps) and steps[i + 1] - a <= max_run:
            b = steps[i + 1]
            bad[a + 1:b + 1] = True
            i += 2
        else:
            bad[a + 1] = True
            i += 1

    # Never "repair" the endpoints; there is nothing to interpolate from.
    bad[0] = bad[-1] = False
    idx_bad = np.where(bad)[0]
    if len(idx_bad) == 0:
        return ep

    good = np.where(~bad)[0]
    for k in idx_bad:
        lo = good[good < k]
        hi = good[good > k]
        if len(lo) == 0 or len(hi) == 0:
            continue
        a, b = int(lo[-1]), int(hi[0])
        if b - a - 1 > max_run:
            continue
        u = (ep.times[k] - ep.times[a]) / max(ep.times[b] - ep.times[a], 1e-9)
        ep.poses[k] = se3.interp_T(ep.poses[a], ep.poses[b], float(u))

    _log(ep, "despike", n_frames=int(len(idx_bad)))
    return ep


# ----------------------------------------------------------------------
# Boundary transients
# ----------------------------------------------------------------------

def trim_boundary_transients(ep: Episode, th: Thresholds | None = None) -> Episode:
    """Cut off a tracking break that sits in the first or last moments.

    Found on real GenRobot data: one recording opens with a single 3.2 deg /
    5 mm jump at t = 0.10 s against 0.2-0.4 deg neighbours, never reversed --
    the VIO settling at start-up. Everything after it is consistent, so the
    honest repair is to drop the handful of frames before the break, not to
    reject 30 s of good demonstration or to interpolate across it.
    """
    th = th or Thresholds()
    if len(ep) < 10:
        return ep
    d_t = ep.dt()
    safe = np.where(np.abs(d_t) < 1e-9, np.nan, d_t)
    dp, dr = se3.pose_deltas(ep.poses)
    vel = np.nan_to_num(dp / safe, nan=0.0, posinf=0.0)
    ang = np.nan_to_num(dr / safe, nan=0.0, posinf=0.0)
    steps = np.union1d(discontinuity_steps(vel, th, continuity_floor(vel, 5e-3)),
                       discontinuity_steps(ang, th, continuity_floor(ang, 5e-2)))
    if len(steps) == 0:
        return ep
    t = ep.times[:-1] - ep.times[0]
    t_end = float(ep.times[-1] - ep.times[0])
    head = steps[t[steps] < th.boundary_s]
    tail = steps[t[steps] > t_end - th.boundary_s]
    i0 = int(head.max()) + 1 if len(head) else 0
    i1 = int(tail.min()) + 1 if len(tail) else len(ep)
    if i0 == 0 and i1 == len(ep):
        return ep
    out = ep.slice(i0, i1)
    _log(out, "trim_boundary", head_frames=i0, tail_frames=len(ep) - i1)
    return out


# ----------------------------------------------------------------------
# Gaps
# ----------------------------------------------------------------------

def split_on_gaps(ep: Episode, max_gap_s: float) -> list:
    """Split an episode wherever a time gap is too long to bridge honestly."""
    d = ep.dt()
    cuts = np.where(d > max_gap_s)[0]
    if len(cuts) == 0:
        return [ep]
    pieces, start = [], 0
    for j, c in enumerate(cuts):
        pieces.append(ep.slice(start, int(c) + 1, suffix=f"_s{j}"))
        start = int(c) + 1
    pieces.append(ep.slice(start, len(ep), suffix=f"_s{len(cuts)}"))
    for p in pieces:
        _log(p, "split_on_gap", max_gap_s=max_gap_s)
    return pieces


def fill_gripper(ep: Episode) -> Episode:
    """Interpolate missing gripper samples (NaN) from their neighbours."""
    g = ep.grip
    ok = np.isfinite(g)
    if ok.all() or not ok.any():
        return ep
    ep = ep.copy()
    idx = np.arange(len(g))
    ep.grip = np.interp(idx, idx[ok], g[ok])
    _log(ep, "fill_gripper", n_frames=int((~ok).sum()))
    return ep


# ----------------------------------------------------------------------
# SE(3) smoothing: constant-acceleration Kalman filter + RTS smoother
# ----------------------------------------------------------------------

def rts_smooth(x: np.ndarray, dt: float, q: float, r: float) -> np.ndarray:
    """Zero-phase smoothing of a (N, D) signal with a constant-accel model.

    Forward Kalman filter, then a Rauch-Tung-Striebel backward pass. Chosen
    over a Butterworth or Savitzky-Golay filter for three reasons that matter
    here: it is zero-lag (the backward pass cancels the filter's phase delay,
    so the smoothed demo does not arrive late at the block); it handles
    endpoints without padding artefacts; and its noise model is explicit, so
    ``q`` and ``r`` have physical meanings (process jerk density and sensor
    noise variance) rather than being knobs.
    """
    x = np.asarray(x, dtype=float)
    n, D = x.shape
    F = np.array([[1, dt, 0.5 * dt * dt], [0, 1, dt], [0, 0, 1]])
    # Discrete white-jerk process noise.
    Q = q * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6],
                      [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                      [dt ** 3 / 6, dt ** 2 / 2, dt]])
    H = np.array([[1.0, 0.0, 0.0]])
    out = np.zeros_like(x)

    for d in range(D):
        xs = np.zeros((n, 3))
        Ps = np.zeros((n, 3, 3))
        xp_all = np.zeros((n, 3))
        Pp_all = np.zeros((n, 3, 3))
        s = np.array([x[0, d], 0.0, 0.0])
        P = np.eye(3)
        for k in range(n):
            if k > 0:
                s = F @ s
                P = F @ P @ F.T + Q
            xp_all[k], Pp_all[k] = s, P
            y = x[k, d] - (H @ s)[0]
            S = (H @ P @ H.T)[0, 0] + r
            K = (P @ H.T)[:, 0] / S
            s = s + K * y
            P = (np.eye(3) - np.outer(K, H[0])) @ P
            xs[k], Ps[k] = s, P
        # RTS backward pass.
        sm = xs.copy()
        for k in range(n - 2, -1, -1):
            C = Ps[k] @ F.T @ np.linalg.inv(Pp_all[k + 1])
            sm[k] = xs[k] + C @ (sm[k + 1] - xp_all[k + 1])
        out[:, d] = sm[:, 0]
    return out


def smooth_se3(ep: Episode, q_pos: float = 2.0, r_pos: float = 1e-6,
               q_rot: float = 20.0, r_rot: float = 1e-4,
               iterations: int = 2) -> Episode:
    """Smooth translation and rotation without leaving the manifold.

    Translation is smoothed directly. Rotation is mapped into the tangent
    space at a reference rotation via the log map, smoothed there as an
    ordinary 3-vector, and mapped back with exp -- so every output is an exact
    rotation matrix, never a denormalized one. The reference is re-centred and
    the pass repeated, which keeps the tangent-space excursion small and the
    linearization accurate even for large reorientations.
    """
    ep = ep.copy()
    n = len(ep)
    if n < 6:
        return ep
    rate = ep.nominal_rate()
    dt = 1.0 / rate if rate > 0 else 1.0 / 60.0

    pos = rts_smooth(ep.positions, dt, q_pos, r_pos)

    Rs = ep.rotations.copy()
    for _ in range(iterations):
        R_ref = Rs[n // 2]
        tan = se3.rotations_to_tangent(Rs, R_ref)
        tan_s = rts_smooth(tan, dt, q_rot, r_rot)
        Rs = se3.tangent_to_rotations(tan_s, R_ref)

    for i in range(n):
        ep.poses[i] = se3.make_T(se3.orthonormalize(Rs[i]), pos[i])
    _log(ep, "smooth_se3", q_pos=q_pos, r_pos=r_pos)
    return ep


# ----------------------------------------------------------------------
# Retiming: time-optimal traversal of a fixed path
# ----------------------------------------------------------------------

def retime_path(points: np.ndarray, v_max, a_max) -> np.ndarray:
    """Time-optimal timestamps for traversing a fixed path, start/end at rest.

    Classic forward-backward integration along arc length (the scalar core of
    TOPP): sweep forward accelerating as hard as the limit allows, sweep
    backward doing the same toward the end, and take the pointwise minimum.
    The result is the fastest schedule that respects both a speed and an
    acceleration bound, and the *path is untouched* -- only when each point is
    reached changes.

    ``points`` is (N, D); works equally for Cartesian positions or joint
    vectors. ``v_max`` / ``a_max`` may be scalars or per-dimension arrays, in
    which case the binding dimension sets the limit for each segment.
    """
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n < 2:
        return np.zeros(n)
    seg = np.diff(pts, axis=0)
    ds = np.linalg.norm(seg, axis=1)

    v_max = np.broadcast_to(np.asarray(v_max, dtype=float), (pts.shape[1],))
    a_max = np.broadcast_to(np.asarray(a_max, dtype=float), (pts.shape[1],))

    # Per-segment scalar limits along the path tangent: the dimension that
    # saturates first determines how fast we may traverse this segment.
    with np.errstate(divide="ignore", invalid="ignore"):
        tang = np.where(ds[:, None] > 1e-12, np.abs(seg) / ds[:, None], 0.0)
        v_lim = np.min(np.where(tang > 1e-9, v_max / tang, np.inf), axis=1)
        a_lim = np.min(np.where(tang > 1e-9, a_max / tang, np.inf), axis=1)
    v_lim = np.where(np.isfinite(v_lim), v_lim, v_max.min())
    a_lim = np.where(np.isfinite(a_lim), a_lim, a_max.min())

    # Curvature ceiling. Arc length alone is blind to direction: a probe that
    # pushes in and backs out is, to a pure arc-length scan, one long straight
    # run, and it would sail through the reversal at cruise speed -- an
    # instantaneous velocity flip. Turning through angle phi over a span ds at
    # speed v needs a normal acceleration of roughly v^2 * phi / ds, so bounding
    # that by a_max caps the speed at sqrt(a_max * ds / phi). A full reversal
    # (phi = pi over a vanishing span) is thereby forced through zero velocity,
    # which is exactly what a real arm must do.
    v_curve = np.full(n, np.inf)
    a_scalar = float(a_max.min())
    for i in range(1, n - 1):
        if ds[i - 1] < 1e-12 or ds[i] < 1e-12:
            continue
        u1 = seg[i - 1] / ds[i - 1]
        u2 = seg[i] / ds[i]
        phi = float(np.arccos(np.clip(np.dot(u1, u2), -1.0, 1.0)))
        if phi > 1e-6:
            span = 0.5 * (ds[i - 1] + ds[i])
            v_curve[i] = np.sqrt(a_scalar * span / phi)

    v = np.zeros(n)
    for i in range(n - 1):                       # forward: accelerate
        v[i + 1] = min(v_lim[i], v_curve[i + 1],
                       np.sqrt(v[i] ** 2 + 2 * a_lim[i] * ds[i]))
    v[-1] = 0.0
    for i in range(n - 2, -1, -1):               # backward: decelerate
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_lim[i] * ds[i]))
    v[0] = 0.0

    t = np.zeros(n)
    for i in range(n - 1):
        vm = v[i] + v[i + 1]
        if ds[i] < 1e-12:
            t[i + 1] = t[i] + 1e-4            # stationary sample: tiny dwell
        elif vm < 1e-9:
            t[i + 1] = t[i] + np.sqrt(2 * ds[i] / max(a_lim[i], 1e-9))
        else:
            t[i + 1] = t[i] + 2 * ds[i] / vm
    return t


def retime_episode(ep: Episode, v_max: float, a_max: float,
                   rate: float = 60.0, only_if_faster: bool = True,
                   w_max: float = 1.5) -> Episode:
    """Retime a Cartesian episode against TCP speed/accel limits.

    ``w_max`` bounds the angular speed (rad/s); 1.5 stays under the 3 rad/s
    gate with margin.

    Takes the slower of the demonstrator's own schedule and the time-optimal
    one at each point -- so a demo that was already within limits keeps its
    human timing (dwell pauses and all), and only the stretches that were too
    fast get slowed. Then resamples onto a uniform clock.
    """
    ep = ep.copy()
    n = len(ep)
    if n < 3:
        return ep
    t_opt = retime_path(ep.positions, v_max, a_max)
    t_orig = ep.times - ep.times[0]

    # Segment-wise: keep whichever schedule is slower on each step.
    d_orig = np.diff(t_orig)
    d_opt = np.diff(t_opt)
    # Rotation is limited separately, as a per-step floor on duration. A cap
    # twist is almost all wrist rotation and barely any translation, so a
    # position-only retime let 4.5x-compressed twists through at 5.7 rad/s.
    # (Folding rotation into the position path's arc length mixed metres and
    # radians and shifted the resampled path of real recordings.)
    dtheta = np.array([se3.geodesic_angle(ep.poses[i][:3, :3], ep.poses[i + 1][:3, :3])
                       for i in range(n - 1)])
    d_new = np.maximum(np.maximum(d_orig, d_opt) if only_if_faster else d_opt,
                       dtheta / max(w_max, 1e-9))
    d_new = np.maximum(d_new, 1e-4)
    t_new = np.concatenate([[0.0], np.cumsum(d_new)])

    stretch = float(t_new[-1] / max(t_orig[-1], 1e-9))
    ep.times = t_new
    # The retimed clock is non-uniform by design; resampling it is part of
    # retiming, not a fix for an irregular input clock, so do not log it as one.
    ep = normalize(ep, target_rate=rate, log_resample=False)
    _log(ep, "retime", stretch=stretch, v_max=v_max, a_max=a_max)
    return ep


# ----------------------------------------------------------------------
# The full Stage-2 sequence
# ----------------------------------------------------------------------

def repair(ep: Episode, th: Thresholds | None = None,
           v_max: float = 0.35, a_max: float = 1.5,
           rate: float | None = None) -> list:
    """Apply the full repair sequence; may return several sub-episodes.

    ``v_max``/``a_max`` default to conservative TCP limits for contact-rich
    work near a bottle -- deliberately well under the arm's capability, the same
    0.5x derating the plan prescribes for first hardware runs.
    """
    th = th or Thresholds()
    if rate is None:
        # Resample at the recording's own rate, capped at 60 Hz: never invent
        # samples a real 30 Hz recording does not have, and never keep the
        # absurd apparent rate of a time-compressed (over-speed) episode.
        native = ep.nominal_rate()
        rate = float(min(round(native), 60)) if native > 0 else 60.0
    out = []
    for piece in split_on_gaps(ep, th.max_gap_s):
        if len(piece) < 30:
            continue
        p = trim_boundary_transients(piece, th)
        p = normalize(p, target_rate=rate)
        p = despike(p, th)
        p = fill_gripper(p)
        p = smooth_se3(p)
        p = retime_episode(p, v_max=v_max, a_max=a_max, rate=rate)
        out.append(p)
    return out
