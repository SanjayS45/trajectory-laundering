"""Stage 1 -- quality gates.

Each gate returns a scalar, a threshold and a verdict. We keep the scalar even
when the gate passes, because the *distribution* of these values across a corpus
is itself a deliverable: it tells Gradient what is wrong with their collection
setup, not merely which episodes to drop.

Verdicts are three-valued:
  PASS   -- within threshold
  REPAIR -- out of threshold but Stage 2/3 can plausibly fix it
  FATAL  -- unfixable; the episode must be rejected or split

The REPAIR/FATAL distinction is the central design judgement in the pipeline.
The rule we apply: a fault is repairable when the underlying demonstration is
recoverable and the repair does not require inventing information. Over-speed is
repairable (the path is intact, only the schedule is wrong). An action/
observation misalignment is not (we cannot know which stream is correct).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import se3
from .episode import Episode

PASS, REPAIR, FATAL = "PASS", "REPAIR", "FATAL"


@dataclass
class GateResult:
    name: str
    value: float
    threshold: float
    verdict: str
    detail: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.verdict == PASS


@dataclass
class GateReport:
    episode_id: str
    results: list = field(default_factory=list)

    def add(self, r: GateResult):
        self.results.append(r)

    @property
    def verdict(self) -> str:
        if any(r.verdict == FATAL for r in self.results):
            return FATAL
        if any(r.verdict == REPAIR for r in self.results):
            return REPAIR
        return PASS

    def failing(self):
        return [r for r in self.results if r.verdict != PASS]

    def reason_codes(self):
        return [r.name for r in self.failing()]

    def as_row(self) -> dict:
        row = {"episode_id": self.episode_id, "verdict": self.verdict,
               "reasons": ";".join(self.reason_codes())}
        for r in self.results:
            row[f"{r.name}_value"] = r.value
            row[f"{r.name}_verdict"] = r.verdict
        return row


@dataclass
class Thresholds:
    """All tunable limits in one place, so the report can state them.

    Defaults are set from the physics, not fitted: ``max_step_trans`` is the
    distance a human hand can plausibly move in one 60 Hz frame (0.5 m/s is
    already brisk for precision work, giving ~8 mm), and the jerk limit comes
    from what a UR5 can track without the controller saturating.
    """
    rate_tol: float = 0.35          # fractional deviation of dt from nominal
    max_gap_s: float = 0.25         # longer -> split, not interpolate
    short_gap_s: float = 0.10       # shorter -> safe to bridge
    max_step_z: float = 12.0        # MAD z-score of a per-frame step velocity
    continuity_window: int = 41     # samples in the local robust-scale window
    # A discontinuity must also stand out from its *immediate* neighbours: at
    # least this many times the smaller adjacent step. A smooth ramp (real
    # wrist turn: 1.6 deg/frame beside 1.5-1.6) fails it; a teleport (5 cm
    # beside 4 mm) or VIO settling (3.2 deg beside 0.3) clears it easily.
    min_step_contrast: float = 2.5
    # An unmatched discontinuity this close to either end is a start-up or
    # shut-down transient (VIO settling), repaired by trimming, not rejected.
    boundary_s: float = 0.5
    max_outlier_run: float = 6      # outlier steps still considered despikeable
    max_net_ratio: float = 0.40     # net/total displacement over outlier steps:
    #                                 low = excursion that returns (repairable),
    #                                 high = permanent drift (unrecoverable)
    # Absolute per-frame ceilings. These exist only to catch genuinely
    # impossible data (a corrupt field, a unit error), NOT to classify
    # tracking jumps -- the excursion/drift test does that, and does it better.
    # Set from human capability, not from the magnitudes we happen to inject:
    # 0.15 m in one 60 Hz frame is 9 m/s, which no hand doing precision
    # manipulation produces.
    hard_step_trans: float = 0.15   # m per frame
    hard_step_rot: float = 1.5      # rad per frame
    max_jerk: float = 400.0         # m/s^3
    # SPARC floor. Measured: clean two-probe demos bottom out around -4.21,
    # because each probe reversal legitimately adds spectral content. Set well
    # clear of that. SPARC is not load-bearing for tremor detection anyway --
    # peak jerk catches tremor on its own -- so SPARC serves as a quality
    # *ranking* signal rather than a reject criterion.
    min_sparc: float = -5.5
    grip_min: float = 0.0
    grip_max: float = 0.085
    max_grip_rate: float = 1.2      # m/s
    # Lag threshold sits in the measured gap between estimator noise and real
    # misalignment. Under heavy tremor the cross-correlation peak wanders by up
    # to 4 frames (0.067 s), which at 0.06 s produced a 5% false-FATAL rate;
    # the injected misalignment is 14 frames (0.233 s). 0.10 s clears the
    # noise with margin. Stated limitation: offsets below ~100 ms are under
    # this estimator's noise floor and are not reliably detected.
    max_causal_lag_s: float = 0.10
    # Peak z-score needed before we believe a lag estimate. Calibrated from
    # measurement, not taste: on clean and genuinely-misaligned episodes the
    # peak scores 1.65-1.90, while episodes whose *position* data is corrupted
    # (tremor, tracking jumps) score 0.0-0.4 because the speed profile they
    # produce has no localizable correlation peak. 1.5 sits in that gap, so a
    # corrupted episode is rejected by the gates that can actually see its
    # fault rather than by a lag number we cannot trust.
    min_causal_confidence: float = 1.5
    max_cart_speed: float = 1.2     # m/s, robot TCP limit
    max_cart_ang_speed: float = 3.0  # rad/s


# ----------------------------------------------------------------------
# Smoothness metrics
# ----------------------------------------------------------------------

def finite_diff(x: np.ndarray, dt: float, order: int = 1) -> np.ndarray:
    """Repeated central differences on a uniformly-sampled signal."""
    out = np.asarray(x, dtype=float)
    for _ in range(order):
        out = np.gradient(out, dt, axis=0)
    return out


def peak_jerk(ep: Episode) -> float:
    """Max |d^3 p / dt^3| over the trajectory, m/s^3.

    Used as the hard reject. It is dimensional and therefore penalizes fast
    demonstrations for being fast, which is why SPARC carries the quality
    ranking instead.
    """
    if len(ep) < 5:
        return 0.0
    rate = ep.nominal_rate()
    if rate <= 0:
        return np.inf
    dt = 1.0 / rate
    jerk = finite_diff(ep.positions, dt, order=3)
    return float(np.max(np.linalg.norm(jerk, axis=1)))


def sparc(speed: np.ndarray, dt: float, cutoff_ratio: float = 0.05,
          max_freq: float = 10.0) -> float:
    """Spectral arc length of a speed profile (Balasubramanian et al. 2012).

    A dimensionless smoothness measure: the arc length of the normalized
    Fourier magnitude spectrum of the speed profile. Invariant to the duration
    and amplitude of the movement, which is exactly the property raw jerk
    lacks. Smooth human reaches land around -1.4; values below about -3 are
    visibly jerky.

    Returns a negative number; more negative means less smooth.
    """
    v = np.asarray(speed, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 8:
        return 0.0

    # Zero-pad to a power of two at least 4x the signal for frequency
    # resolution, as the original method prescribes.
    n = int(2 ** np.ceil(np.log2(len(v) * 4)))
    V = np.abs(np.fft.rfft(v, n=n))
    if V[0] <= 0 and V.max() <= 0:
        return 0.0
    V = V / V.max()
    freq = np.fft.rfftfreq(n, d=dt)

    # Adaptive cutoff: the lesser of a fixed ceiling and the last frequency
    # whose normalized magnitude still exceeds the cutoff ratio.
    above = np.where(V >= cutoff_ratio)[0]
    f_adaptive = freq[above[-1]] if len(above) else freq[-1]
    f_c = min(max_freq, float(f_adaptive))
    if f_c <= 0:
        return 0.0

    sel = freq <= f_c
    if sel.sum() < 4:
        return 0.0
    f = freq[sel]
    Vs = V[sel]

    # Arc length of (normalized frequency, normalized magnitude) curve.
    df = np.diff(f) / f_c
    dV = np.diff(Vs)
    return float(-np.sum(np.sqrt(df ** 2 + dV ** 2)))


def _uniform_channels(ep: Episode, dt: float):
    """Positions and gripper width resampled onto a uniform clock.

    Timing analysis must run on real time, not sample index. A recording with
    a long dropout has a hole in its timestamps; treated as uniformly spaced,
    every filter and derivative is computed straight across the hole. That
    smeared the motion profile enough to hide a genuine 233 ms stream
    misalignment (reported as 67 ms) on an episode that also had a dropout,
    and the episode went on to be salvaged into the "clean" dataset. Both
    channels are interpolated onto the same uniform grid, so their relative
    timing -- the thing being measured -- is preserved exactly.
    """
    t = np.asarray(ep.times, dtype=float)
    g = np.asarray(ep.grip, dtype=float).copy()
    ok = np.isfinite(g)
    if not ok.all():
        # Interpolate across missing samples rather than substituting a
        # constant: median-filling injects artificial step edges whose
        # derivative drags the lag estimate off zero.
        idx = np.arange(len(g))
        g = np.interp(idx, idx[ok], g[ok]) if ok.any() else np.zeros_like(g)
    pos = ep.positions
    if len(t) < 2 or not np.all(np.diff(t) > 0):
        return pos, g                        # non-monotonic: gated elsewhere
    grid = np.arange(t[0], t[-1], dt)
    pos_u = np.column_stack([np.interp(grid, t, pos[:, k]) for k in range(3)])
    return pos_u, np.interp(grid, t, g)


def _lowpass_speeds(pos: np.ndarray, dt: float, cutoff_hz: float = 3.0):
    """TCP speed from zero-phase low-passed, uniformly sampled positions.

    Periodic disturbance is the failure mode this exists for. Tremor puts a
    periodic component into the speed profile, the cross-correlation then has
    peaks at several lags, and one can beat the true zero-lag peak *with high
    confidence* -- tremor episodes were reported as 0.17-0.25 s misalignments,
    indistinguishable from a real one, so no threshold could separate them.

    Low-passing removes the tremor (8-16 Hz) while keeping the motion and the
    gripper events (both < 3 Hz). It must be *zero-phase* -- a forward-backward
    pass -- because an ordinary causal filter delays its output, and a gate that
    measures timing cannot use a filter that changes timing. Same reasoning as
    the RTS smoother in Stage 2.
    """
    from scipy.signal import butter, filtfilt

    n = len(pos)
    nyq = 0.5 / dt
    if n >= 30 and cutoff_hz < nyq:
        b, a = butter(2, cutoff_hz / nyq)
        pos = filtfilt(b, a, pos, axis=0,
                       padlen=min(3 * max(len(a), len(b)), n - 1))
    return np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt


def estimate_causal_lag(ep: Episode) -> float:
    """Lag (seconds) between gripper activity and TCP motion.

    Cross-correlates |d(grip)/dt| against TCP speed. For a correctly-muxed
    recording the two streams are aligned and the peak sits at zero lag. A
    nonzero peak means the action and observation streams are offset -- the
    classic off-by-N bug that is invisible in playback and silently poisons
    anything trained on the data.

    Sign convention: positive means the gripper signal *trails* the motion.
    """
    if len(ep) < 16:
        return 0.0, 0.0
    rate = ep.nominal_rate()
    if rate <= 0:
        return 0.0, 0.0
    dt = 1.0 / rate

    pos_u, g = _uniform_channels(ep, dt)
    # Sanitize the gripper channel before correlating. Out-of-range garbage
    # would dominate the cross-correlation and produce a spurious lag estimate,
    # making one broken channel look like two independent faults.
    finite = g[np.isfinite(g)]
    if len(finite):
        lo, hi = np.percentile(finite, [2, 98])
        if hi > lo:
            g = np.clip(g, lo, hi)
    a = np.abs(np.gradient(g, dt))
    # The cutoff follows the recording's time scale. 3 Hz is right for a
    # 30-60 Hz recording of human motion; an over-speed (time-compressed)
    # demo has all its motion at proportionally higher frequency, and a fixed
    # 3 Hz filter distorted it enough to report a 0.2 s lag with high
    # confidence on every compressed cap-unscrew demo. Real recordings
    # (<= 60 Hz) keep exactly 3 Hz.
    cutoff = 3.0 * max(rate / 60.0, 1.0)
    b = np.nan_to_num(_lowpass_speeds(pos_u, dt, cutoff_hz=cutoff), nan=0.0)

    # Median-filter the speed profile as well. This gate asks a question about
    # *timing*, so it must not be derailed by corruption in the position
    # channel: a single spike or tracking jump injects a transient that drags
    # the correlation peak to a meaningless lag. Other gates exist to catch
    # those faults; this one should answer its own question robustly.
    if len(b) >= 5:
        k = 5
        pad = np.pad(b, k // 2, mode="edge")
        b = np.array([np.median(pad[i:i + k]) for i in range(len(b))])

    m = min(len(a), len(b))
    a, b = a[:m], b[:m]

    a = a - a.mean()
    b = b - b.mean()
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0, 0.0
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)

    max_shift = min(m // 3, int(0.5 * rate))
    if max_shift < 2:
        return 0.0, 0.0
    lags = np.arange(-max_shift, max_shift + 1)
    corr = np.array([np.dot(np.roll(a, int(l)), b) for l in lags])

    k = int(np.argmax(corr))
    peak = float(corr[k])

    # Confidence in the lag estimate, and why it is needed.
    #
    # A gripper trace is nearly flat apart from two transitions (close at the
    # start, open at the end), so its correlation against TCP speed can be weak
    # and broad. Taking the argmax unconditionally then reports whatever lag
    # the noise happens to favour, and we would reject perfectly good episodes
    # on the strength of a statistic we cannot actually estimate. That is worse
    # than not testing at all: a false FATAL silently discards good data and
    # nothing downstream reveals the mistake.
    #
    # So we require the peak to stand clear of the rest of the correlation
    # curve before we believe it. Confidence is the peak's z-score against the
    # spread of all other lags; a genuine stream misalignment produces a tall,
    # sharply localized peak and scores high.
    spread = float(np.std(corr)) + 1e-12
    others = np.delete(corr, k)
    confidence = (peak - float(np.median(others))) / spread
    if peak < 0.12:
        confidence = 0.0

    # An argmax on the edge of the search range is not a peak: the correlation
    # was still rising when we ran out of lags to test, so the true maximum
    # lies outside the window and this value is a lower bound at best.
    # Trusting it yields confidently-wrong lags at exactly +/-max_shift, which
    # is how a tremor-corrupted episode got reported as a 0.5 s misalignment.
    if k <= 1 or k >= len(lags) - 2:
        confidence = 0.0

    return float(lags[k] * dt), float(confidence)


# ----------------------------------------------------------------------
# Individual gates
# ----------------------------------------------------------------------

def gate_timestamps(ep: Episode, th: Thresholds) -> list:
    out = []
    d = ep.dt()

    n_back = int(np.sum(d <= 0)) + int(np.sum(~np.isfinite(ep.times)))
    out.append(GateResult(
        "timestamp_monotonic", float(n_back), 0.0,
        FATAL if n_back > 0 else PASS,
        {"n_nonmonotonic": n_back}))

    pos = d[d > 0]
    if len(pos) == 0:
        out.append(GateResult("timestamp_rate", np.inf, th.rate_tol, FATAL))
        out.append(GateResult("timestamp_gap", np.inf, th.max_gap_s, FATAL))
        return out

    nominal = float(np.median(pos))
    rel = float(np.max(np.abs(pos - nominal)) / nominal) if nominal > 0 else np.inf
    gap = float(np.max(pos))

    # A rate deviation that is purely a long gap is reported by the gap gate;
    # this one is about sustained jitter in the sample clock.
    out.append(GateResult(
        "timestamp_rate", rel, th.rate_tol,
        PASS if rel <= th.rate_tol else REPAIR,
        {"nominal_dt": nominal}))

    if gap <= max(th.short_gap_s, nominal * (1 + th.rate_tol)):
        verdict = PASS
    elif gap <= th.max_gap_s:
        verdict = REPAIR
    else:
        verdict = FATAL      # too long to bridge honestly -> split or reject
    out.append(GateResult("timestamp_gap", gap, th.max_gap_s, verdict,
                          {"n_gaps": int(np.sum(pos > th.short_gap_s))}))
    return out


def _mad(x: np.ndarray) -> float:
    """Median absolute deviation, scaled to be a consistent sigma estimate."""
    med = float(np.median(x))
    return 1.4826 * float(np.median(np.abs(x - med))) + 1e-12


def rolling_robust_z(x: np.ndarray, window: int = 41,
                     floor: float = 1e-3) -> np.ndarray:
    """Outlier score of each sample against its *local* neighbourhood.

    A single global median/MAD is the wrong noise model for a manipulation
    demonstration, and this was a real bug before it was a refinement. These
    trajectories have sharply distinct phases -- a brisk approach, a slow
    controlled push, a stationary dwell. Pooled across all of them, the global
    MAD is dominated by the dwell, where the step size is essentially zero. Any
    ordinary motion elsewhere then scores as a 50-sigma outlier and perfectly
    good episodes get rejected.

    Scoring each sample against a sliding window instead makes the statistic
    phase-local: a step is suspicious when it disagrees with its own
    neighbours, which is what "discontinuity" actually means.

    ``floor`` lower-bounds the scale estimate so that a genuinely motionless
    stretch cannot divide by ~0 and manufacture infinite z-scores.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return np.zeros(0)
    half = max(int(window) // 2, 1)
    z = np.zeros(n)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        w = x[lo:hi]
        med = float(np.median(w))
        scale = max(1.4826 * float(np.median(np.abs(w - med))), floor)
        z[i] = abs(x[i] - med) / scale
    return z


def continuity_floor(speed: np.ndarray, absolute: float,
                     frac: float = 0.15) -> float:
    """Lower bound on the local outlier scale for one episode.

    Two floors, take the larger. The absolute one (5 mm/s, 0.05 rad/s) stops a
    motionless stretch from dividing by ~0. The relative one -- a fraction of
    the episode's 95th-percentile speed -- encodes what "discontinuity" should
    mean: a step is suspicious when it is large *relative to how this episode
    normally moves*, not merely relative to a stationary neighbourhood.

    Without the relative floor, any acceleration-bounded profile that leaves a
    long dwell (exactly what time-optimal retiming produces) scores as a
    25-sigma outlier at the dwell boundary, and the pipeline would reject its
    own repairs. The 95th percentile, not the max, is used deliberately: a
    tracking jump *is* the max of its own episode, and letting it set the floor
    would let it hide itself.
    """
    v = np.asarray(speed, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return absolute
    return max(absolute, frac * float(np.percentile(v, 95)))


def discontinuity_steps(speed: np.ndarray, th: "Thresholds",
                        floor: float) -> np.ndarray:
    """Indices of per-step speeds that are genuine discontinuities.

    Two tests, both required. Far from the local typical value (rolling robust
    z-score) -- and far from the immediate neighbours (contrast against the
    *smaller* adjacent step). The second test was added after real GenRobot
    data: on slow demonstrations the local scale shrinks until an ordinary,
    smooth wrist rotation scores 12+ sigma, yet its neighbouring steps are
    nearly identical. A teleport or tracking break is a step several times
    larger than at least one neighbour. Using the smaller neighbour keeps a
    two-step spike (out, then back) detectable: each of its steps still has
    one small neighbour.

    Shared by the continuity gate and the despiker so the two can never
    disagree about what counts as a discontinuity.
    """
    v = np.asarray(speed, dtype=float)
    z = rolling_robust_z(v, window=th.continuity_window, floor=floor)
    left = np.concatenate([[np.inf], v[:-1]])
    right = np.concatenate([v[1:], [np.inf]])
    nb = np.maximum(np.minimum(left, right), floor)
    contrast = v / nb
    return np.where((z > th.max_step_z) & (contrast >= th.min_step_contrast))[0]


def gate_continuity(ep: Episode, th: Thresholds) -> list:
    """Per-step SE(3) continuity -- the SLAM-jump detector.

    This gate detects *discontinuity*, which is emphatically not the same thing
    as excessive speed, and the distinction drives the whole repair strategy.
    An episode recorded uniformly too fast has a perfectly continuous path and
    is fixed by retiming (see :func:`gate_speed`). An episode with a tracking
    jump has one or two steps wildly out of family with their neighbours and is
    fixed -- if at all -- by despiking.

    So we score each step against the trajectory's *own* step distribution
    using a median-absolute-deviation z-score, rather than against an absolute
    per-frame bound. A uniform time-compression leaves the z-scores untouched;
    a 5 cm teleport stands out at 50+ sigma. An absolute ceiling is retained
    only to catch the physically impossible.

    Two further refinements earn their complexity:

    * Steps are divided by their own ``dt`` before scoring, so the statistic is
      a velocity rather than a displacement. A dropout produces a large step
      across a correspondingly large time gap -- unremarkable velocity, and
      properly the gap gate's business, not ours. A tracking jump produces a
      large step across a *normal* interval, which is what we want to catch.

    * Among genuine outliers we distinguish an *excursion* from a *drift* by
      summing the outlier step vectors. A jump that snaps back contributes two
      nearly opposite displacements which cancel, so the net is near zero and
      the data is recoverable by interpolation. A permanent relocalization
      contributes one unmatched displacement, the net is the full offset, and
      the episode is unrecoverable. Without this test the two are
      indistinguishable, and we would either reject repairable data or accept
      corrupt data.
    """
    if len(ep) < 5:
        return [GateResult("continuity_trans", 0.0, th.max_step_z, PASS),
                GateResult("continuity_rot", 0.0, th.max_step_z, PASS)]

    dp, dr = se3.pose_deltas(ep.poses)
    d_t = ep.dt()
    safe_dt = np.where(np.abs(d_t) < 1e-9, np.nan, d_t)
    vel = np.nan_to_num(np.abs(dp / safe_dt), nan=0.0, posinf=0.0)
    ang = np.nan_to_num(np.abs(dr / safe_dt), nan=0.0, posinf=0.0)

    disp = np.diff(ep.positions, axis=0)      # (N-1, 3) step vectors

    t_step = ep.times[:-1] - ep.times[0]
    t_end = float(ep.times[-1] - ep.times[0])

    def score(speed, step_mag, hard_limit, vectors=None, floor=1e-3):
        z = rolling_robust_z(speed, window=th.continuity_window, floor=floor)
        max_z = float(np.max(z))
        idx = discontinuity_steps(speed, th, floor)
        n_out = int(len(idx))
        if n_out == 0:
            return max_z, PASS, n_out, 0.0

        # Excursion vs drift.
        if vectors is not None:
            net = float(np.linalg.norm(vectors[idx].sum(axis=0)))
            total = float(np.sum(np.linalg.norm(vectors[idx], axis=1))) + 1e-12
        else:
            net = float(abs(step_mag[idx].sum()))
            total = float(np.sum(np.abs(step_mag[idx]))) + 1e-12
        ratio = net / total

        recoverable = (ratio <= th.max_net_ratio
                       and n_out <= th.max_outlier_run
                       and float(np.max(step_mag)) <= hard_limit)
        # An unmatched break confined to the first or last moments is a
        # start-up/shut-down transient: trimming that end loses a fraction of a
        # second and leaves a consistent episode, so it is repairable.
        at_edge = np.all((t_step[idx] < th.boundary_s)
                         | (t_step[idx] > t_end - th.boundary_s))
        if not recoverable and at_edge and n_out <= th.max_outlier_run:
            recoverable = True
        return max_z, (REPAIR if recoverable else FATAL), n_out, ratio

    z_t, v_t, n_t, r_t = score(vel, dp, th.hard_step_trans, disp,
                               floor=continuity_floor(vel, 5e-3))
    z_r, v_r, n_r, r_r = score(ang, dr, th.hard_step_rot,
                               floor=continuity_floor(ang, 5e-2))

    return [
        GateResult("continuity_trans", z_t, th.max_step_z, v_t,
                   {"n_outliers": n_t, "net_ratio": r_t,
                    "max_step_m": float(np.max(dp))}),
        GateResult("continuity_rot", z_r, th.max_step_z, v_r,
                   {"n_outliers": n_r, "net_ratio": r_r,
                    "max_step_rad": float(np.max(dr))}),
    ]


def gate_smoothness(ep: Episode, th: Thresholds) -> list:
    rate = ep.nominal_rate()
    dt = 1.0 / rate if rate > 0 else 1.0 / 60.0
    j = peak_jerk(ep)
    sp = sparc(np.nan_to_num(ep.speeds(), nan=0.0), dt)
    return [
        GateResult("jerk", j, th.max_jerk,
                   PASS if j <= th.max_jerk else REPAIR),
        # Ranking only. On cap-unscrew demos the twist is nearly pure
        # rotation, so the translational speed profile is a train of small
        # pulses and SPARC drops to about -7.8 after zero-lag smoothing on
        # every clean demo (-4.2 before). As a REPAIR trigger it marked all
        # of them unrepairable. It stays in the manifest for ranking.
        GateResult("sparc", sp, th.min_sparc, PASS,
                   {"below_floor": bool(sp < th.min_sparc)}),
    ]


def gate_speed(ep: Episode, th: Thresholds) -> list:
    """Cartesian speed against the robot's tracking capability.

    Over-speed is always REPAIR, never FATAL: the path is intact and retiming
    recovers it. This is the gate that pays for the TOPP stage.
    """
    v = np.nan_to_num(ep.speeds(), nan=0.0)
    w = np.nan_to_num(ep.angular_speeds(), nan=0.0)
    mv = float(np.max(v)) if len(v) else 0.0
    mw = float(np.max(w)) if len(w) else 0.0
    return [
        GateResult("cart_speed", mv, th.max_cart_speed,
                   PASS if mv <= th.max_cart_speed else REPAIR),
        GateResult("cart_ang_speed", mw, th.max_cart_ang_speed,
                   PASS if mw <= th.max_cart_ang_speed else REPAIR),
    ]


def _no_gripper(ep: Episode) -> bool:
    """True when the recording simply has no gripper channel.

    Real GenRobot DAS/Ego recordings carry no gripper-width stream. That is an
    absent channel, not a broken one, and must not be scored as 100% NaN.
    """
    return ep.meta.get("has_gripper", True) is False


def gate_gripper(ep: Episode, th: Thresholds) -> list:
    if _no_gripper(ep):
        na = {"available": False}
        return [GateResult("grip_nan", 0.0, 0.0, PASS, na),
                GateResult("grip_range", 0.0, 0.0, PASS, na),
                GateResult("grip_rate", 0.0, th.max_grip_rate, PASS, na)]
    g = np.asarray(ep.grip, dtype=float)
    n_nan = int(np.sum(~np.isfinite(g)))
    finite = g[np.isfinite(g)]

    out = [GateResult(
        "grip_nan", float(n_nan), 0.0,
        PASS if n_nan == 0 else (REPAIR if n_nan <= 0.05 * max(len(g), 1)
                                 else FATAL),
        {"n_nan": n_nan})]

    if len(finite) == 0:
        out.append(GateResult("grip_range", np.inf, th.grip_max, FATAL))
        out.append(GateResult("grip_rate", np.inf, th.max_grip_rate, FATAL))
        return out

    # Worst excursion outside the mechanism's physical range. Out-of-range is
    # fatal, not repairable: it means the encoder or calibration is wrong, so we
    # cannot trust any of that channel, including the in-range samples.
    over = float(max(finite.max() - th.grip_max, th.grip_min - finite.min(), 0.0))
    out.append(GateResult("grip_range", over, 0.0,
                          PASS if over <= 1e-9 else FATAL,
                          {"min": float(finite.min()),
                           "max": float(finite.max())}))

    rate = ep.nominal_rate()
    if rate > 0 and len(finite) > 2:
        gr = float(np.max(np.abs(np.gradient(np.nan_to_num(
            g, nan=float(np.nanmedian(finite))), 1.0 / rate))))
    else:
        gr = 0.0
    out.append(GateResult("grip_rate", gr, th.max_grip_rate,
                          PASS if gr <= th.max_grip_rate else REPAIR))
    return out


def gate_causality(ep: Episode, th: Thresholds) -> list:
    """Action/observation stream alignment.

    Only fires when the lag estimate is trustworthy. An unmeasurable lag is
    reported as PASS with the confidence recorded, not guessed at -- see
    :func:`estimate_causal_lag` for why that matters.
    """
    if _no_gripper(ep):
        # Nothing to align the motion against. Report it as untested rather
        # than as passed-on-evidence.
        return [GateResult("causal_lag", 0.0, th.max_causal_lag_s, PASS,
                           {"available": False})]
    lag, conf = estimate_causal_lag(ep)
    misaligned = abs(lag) > th.max_causal_lag_s
    trusted = conf >= th.min_causal_confidence
    return [GateResult(
        "causal_lag", abs(lag), th.max_causal_lag_s,
        FATAL if (misaligned and trusted) else PASS,
        {"signed_lag_s": lag, "confidence": conf, "trusted": bool(trusted)})]


def gate_length(ep: Episode, th: Thresholds) -> list:
    n = len(ep)
    return [GateResult("length", float(n), 30.0,
                       PASS if n >= 30 else FATAL, {"n_samples": n})]


ALL_GATES = (gate_length, gate_timestamps, gate_continuity, gate_smoothness,
             gate_speed, gate_gripper, gate_causality)


def evaluate(ep: Episode, th: Thresholds | None = None) -> GateReport:
    """Run every gate and collect the verdicts."""
    th = th or Thresholds()
    rep = GateReport(ep.episode_id)
    for g in ALL_GATES:
        for r in g(ep, th):
            rep.add(r)
    return rep
