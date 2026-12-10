"""Validate the full bimanual timeline consumed by the HexFellow retargeter."""
import csv
from dataclasses import dataclass
import gzip

import numpy as np


@dataclass
class Hand:
    xyz: np.ndarray
    quat: np.ndarray
    encoders: np.ndarray
    has_encoders: np.ndarray


def read_timeline(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError("Need at least two paired pose samples")

    def column(key):
        try:
            return np.array([float(r[key]) if r[key] else np.nan for r in rows])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Missing or invalid numeric column {key}") from exc

    t = column("seconds_from_first_pose")
    if not np.isfinite(t).all():
        raise ValueError("Nonfinite recording time")
    dt = np.diff(t)
    bad = np.flatnonzero((dt <= 0) | (dt > .1 + 1e-9))
    if len(bad):
        i = bad[0]
        raise ValueError(f"Pose clock step {dt[i]:.6f} s after {t[i]:.6f} s is outside (0, 0.1]")

    hands = {}
    for side in ("left", "right"):
        def columns(names):
            return np.column_stack([column(f"{side}_{name}") for name in names])

        key = f"{side}_position_status"
        unresolved = next((i for i, r in enumerate(rows) if r.get(key) not in {"observed", "estimated"}), None)
        if unresolved is not None:
            raise ValueError(f"Unresolved pose: {side} position withheld or missing at {t[unresolved]:.6f} s")
        xyz = columns([f"candidate_floor_{axis}_m" for axis in "xyz"])
        quat = columns([f"raw_floor_q{axis}" for axis in "xyzw"])
        for name, valid in [
            ("position", np.isfinite(xyz).all(axis=1)),
            ("orientation", np.isfinite(quat).all(axis=1) & (abs(np.linalg.norm(quat, axis=1) - 1) <= .01)),
        ]:
            if not valid.all():
                raise ValueError(f"Invalid {side} {name} at {t[np.flatnonzero(~valid)[0]]:.6f} s")
        enc = columns(["jaw_left_encoder_deg", "jaw_right_encoder_deg"])
        good = np.isfinite(enc).all(axis=1)
        stamps = t[good]
        if not len(stamps):
            raise ValueError(f"No paired {side} jaw encoders")
        if stamps[0] - t[0] > .03 + 1e-9 or t[-1] - stamps[-1] > .03 + 1e-9:
            raise ValueError(f"{side} jaw encoder coverage ends more than 30 ms from a recording boundary")
        gaps = np.flatnonzero(np.diff(stamps) > .1 + 1e-9)
        if len(gaps):
            raise ValueError(f"{side} jaw encoder gap exceeds 100 ms after {stamps[gaps[0]]:.6f} s")
        ages = column(f"{side}_sensor_age_ms")
        bad_age = good & (~np.isfinite(ages) | (ages < 0) | (ages > 100))
        if bad_age.any():
            raise ValueError(f"Stale or noncausal {side} jaw encoders at {t[np.flatnonzero(bad_age)[0]]:.6f} s")
        hands[side] = Hand(xyz, quat, enc, good)
    return t, hands


def check_timeline(path):
    try:
        read_timeline(path)
    except (ValueError, EOFError, gzip.BadGzipFile) as exc:
        return {"status": "blocked", "reason": str(exc)}
    return {"status": "passed", "reason": "Both wrists, timebase and four jaw encoders passed"}
