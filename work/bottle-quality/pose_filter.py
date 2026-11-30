"""Screen UMI tracker samples and interpolate bounded position gaps offline."""

import numpy as np


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(edges[::2], edges[1::2]))


def analyze(t, rows, side, *, short_holds=False):
    observations = [record.get(side) or {} for _, record in rows]
    p = np.array([[obs.get(k) for k in "xyz"] for obs in observations], dtype=float)
    q = np.array(
        [
            obs["q"]
            if isinstance(obs.get("q"), (list, tuple, np.ndarray))
            and len(obs["q"]) == 4
            else [np.nan] * 4
            for obs in observations
        ],
        dtype=float,
    )
    lock = np.array([obs.get("locked") is True for obs in observations])
    norm = np.linalg.norm(q, axis=1)
    dt = np.diff(t)
    dp = np.linalg.norm(np.diff(p, axis=0), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.sum(q[:-1] * q[1:], axis=1) / (norm[:-1] * norm[1:])
    angle = np.degrees(2 * np.arccos(np.clip(abs(cosine), 0, 1)))
    valid = (
        lock
        & np.isfinite(p).all(axis=1)
        & np.isfinite(q).all(axis=1)
        & (abs(norm - 1) < 0.01)
    )
    status = np.full(len(t), "observed", dtype=object)
    status[~valid] = "invalid_pose"
    events = []
    for i in np.flatnonzero((dp >= 0.01) & (dp / dt >= 1.0)):
        start = i
        while start > 0 and dp[start - 1] < 1e-9:
            start -= 1
        held = t[i] - t[start]
        restart = i + 1
        if held >= 0.20 or (short_holds and i - start >= 2):
            status[start:restart] = "unresolved_hold"
            kind = "frozen_position_then_jump"
        else:
            status[restart] = "review_step"
            kind = "unexplained_position_step"
        events.append(
            dict(
                side=side,
                kind=kind,
                start=int(start),
                last=int(i),
                restart=int(restart),
                step_cm=float(dp[i] * 100),
                speed=float(dp[i] / dt[i]),
            )
        )
    for start, end in runs(dp < 1e-9):
        if t[end] - t[start] >= 0.20 and not np.any(
            status[start : end + 1] != "observed"
        ):
            status[start : end + 1] = "review_constant"
            events.append(
                dict(
                    side=side,
                    kind="constant_position_review",
                    start=int(start),
                    last=int(end),
                )
            )
    for i in np.flatnonzero((angle >= 8) & (angle / dt >= 600)):
        status[i + 1] = "review_rotation"
        events.append(
            dict(side=side, kind="orientation_step", start=int(i), last=int(i + 1))
        )
    for i in np.flatnonzero(dt > 0.030):
        events.append(
            dict(side=side, kind="timestamp_gap", start=int(i), last=int(i + 1))
        )
        if status[i + 1] == "observed":
            status[i + 1] = "review_time_gap"
    return dict(
        position=p,
        quaternion=q,
        locked=lock,
        status=status,
        events=events,
        angles=angle,
        valid=valid,
    )


def bounded_chord(t, p, a, b):
    """Position along the endpoint chord, eased using the observed entry and exit speeds."""
    delta = p[b] - p[a]
    length = np.linalg.norm(delta)
    duration = t[b] - t[a]
    u = (t[a : b + 1] - t[a]) / duration
    before = np.where((t >= t[a] - 0.055) & (t < t[a]))[0]
    after = np.where((t > t[b]) & (t <= t[b] + 0.055))[0]
    if len(before) < 2 or len(after) < 2 or length < 1e-6:
        raise ValueError("Insufficient boundary evidence")
    v0 = (p[a] - p[before[0]]) / (t[a] - t[before[0]])
    v1 = (p[after[-1]] - p[b]) / (t[after[-1]] - t[b])
    rates = np.maximum(0, np.array([v0 @ delta, v1 @ delta]) * duration / length**2)
    rates *= min(1, 3 / max(np.linalg.norm(rates), 1e-12))
    f = (
        (-2 * u**3 + 3 * u * u)
        + (u**3 - 2 * u * u + u) * rates[0]
        + (u**3 - u * u) * rates[1]
    )
    return p[a] + f[:, None] * delta, f


def image_support(tracks, t, fraction):
    """Check independent 2D feature tracks covering both endpoints of this interval."""
    supported = None
    for times, pixels, scores in tracks:
        lo = np.searchsorted(times, t[0], side="right") - 1
        hi = np.searchsorted(times, t[-1])
        if lo < 0 or hi >= len(times) or hi - lo < 4:
            continue
        ts = times[lo : hi + 1]
        points = pixels[lo : hi + 1]
        if np.diff(ts).max() > 0.10 or scores[lo : hi + 1].min() < 0.80:
            continue
        ends = np.array([np.interp(t[[0, -1]], ts, xy) for xy in points.T]).T
        chord = ends[1] - ends[0]
        length = np.linalg.norm(chord)
        if length < 12:
            continue
        inside = (ts > t[0]) & (ts < t[-1])
        if inside.sum() < 3:
            continue
        offset = points[inside] - ends[0]
        progress = offset @ chord / length**2
        error = abs(progress - np.interp(ts[inside], t, fraction))
        sideways = np.linalg.norm(offset - progress[:, None] * chord, axis=1)
        if (
            np.any(np.diff(np.r_[0, progress, 1]) < 0)
            or error.max() > 0.10
            or sideways.max() > 0.15 * length
        ):
            return False
        supported = True
    return supported


def candidates(arm, t):
    """Combine an isolated jump out and back; otherwise retain each detected event."""
    steps = arm["events"]
    jumps = {e["last"]: e for e in steps if "restart" in e}
    consumed = set()
    p = arm["position"]
    for e in steps:
        a = e["start"]
        b = e.get("restart", e["last"])
        kind = e["kind"]
        if "restart" in e:
            edge = e["last"]
            if edge in consumed:
                continue
            if b in jumps:
                excursion = np.linalg.norm(p[b] - p[edge])
                net = np.linalg.norm(p[b + 1] - p[edge])
                if excursion >= max(0.025, 3 * net):
                    consumed.add(b)
                    if kind == "frozen_position_then_jump" and t[edge] - t[a] >= 0.20:
                        yield "constant_position_review", a, edge
                    yield "isolated_spike", edge, b + 1
                    continue
        yield kind, a, b
    for a, end in runs(~arm["valid"]):
        yield "invalid_pose", a, end - 1


def propose(t, arm, kind, a, b, blocked, tracks):
    p = arm["position"]
    duration = t[b] - t[a]
    if a == 0 or b == len(t) - 1:
        return None, "missing_boundary"
    if duration > 0.35:
        return None, "interval_too_long"
    lo = np.searchsorted(t, t[a] - 0.055)
    hi = np.searchsorted(t, t[b] + 0.055, side="right") - 1
    if a - lo < 3 or hi - b < 3:
        return None, "insufficient_neighbor_samples"
    if np.any(np.diff(t[lo : hi + 1]) > 0.030) or not arm["valid"][lo : hi + 1].all():
        return None, "invalid_or_discontinuous_context"
    # Each candidate contributes one count within its own span. Other events are
    # excluded throughout the two velocity windows, including overlapping events.
    if (
        np.any(blocked[lo:a])
        or np.any(blocked[b + 1 : hi + 1])
        or np.any(blocked[a : b + 1] > 1)
    ):
        return None, "nearby_tracking_event"

    delta = p[b] - p[a]
    travel = np.linalg.norm(delta)
    if travel > 0.15 or travel / duration > 1.0:
        return None, "large_displacement_or_speed"
    v0 = (p[a] - p[lo]) / (t[a] - t[lo])
    v1 = (p[hi] - p[b]) / (t[hi] - t[b])
    fractions = (t[a : b + 1] - t[a]) / duration
    if travel < 1e-6 or kind == "isolated_spike":
        path = p[a] + fractions[:, None] * delta
    else:
        path, fractions = bounded_chord(t, p, a, b)

    # Hiding the interior should lead to nearly the same endpoint when projecting
    # in either direction. Longer gaps require separate visual evidence.
    camera = (
        image_support(tracks, t[a : b + 1], fractions)
        if kind == "frozen_position_then_jump"
        else None
    )
    if camera is False:
        return None, "camera_disagrees"
    prediction_error = max(np.linalg.norm(v * duration - delta) for v in (v0, v1))
    if duration <= 0.12 and prediction_error <= min(0.007, 0.003 + 0.15 * travel):
        for i, j, v in ((lo, a, v0), (b, hi, v1)):
            residual = p[i : j + 1] - (p[i] + (t[i : j + 1] - t[i])[:, None] * v)
            if np.linalg.norm(residual, axis=1).max() > 0.003:
                return None, "inconsistent_neighbor_motion"
        return path, "two_sided_motion"
    if camera is True:
        return path, "camera_supported"
    return None, "insufficient_motion_or_camera_evidence"


def filter_hand(t, rows, side, tracks=()):
    arm = analyze(t, rows, side, short_holds=True)
    issues = sorted(candidates(arm, t), key=lambda e: e[1])
    blocked = np.zeros(len(t), dtype=int)
    for _, a, b in issues:
        blocked[a : b + 1] += 1
    clean = arm["position"].copy()
    state = np.full(len(t), "observed", dtype=object)
    events = []
    for kind, a, b in issues:
        path = None
        reason = kind
        if kind in ("frozen_position_then_jump", "isolated_spike"):
            path, reason = propose(t, arm, kind, a, b, blocked, tracks)
        events.append(
            dict(
                kind=kind,
                start=a,
                end=b,
                decision="review" if path is None else "repaired",
                reason=reason,
                estimated_samples=0 if path is None else b - a - 1,
            )
        )
        if path is not None:
            clean[a + 1 : b] = path[1:-1]
            state[a + 1 : b] = "estimated"
        else:
            # A timestamp gap affects continuity even when both endpoint poses are valid.
            # Preserve its endpoints and mark the arrival sample for downstream review.
            first, stop = a, b + 1
            if kind in (
                "timestamp_gap",
                "orientation_step",
                "unexplained_position_step",
            ):
                first = b
            if kind == "frozen_position_then_jump":
                first, stop = (a + 1 if a else a), b
            if kind == "isolated_spike":
                first, stop = a + 1, b
            state[first:stop] = "review"
            clean[first:stop] = np.nan
    return arm, clean, state, events
