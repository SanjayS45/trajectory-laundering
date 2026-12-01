"""Estimate tracker-to-grasp offsets for this bottle recording using loaded-finger intervals."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from retarget import SIDES


def fit(timeline, fixture):
    f = fixture["contact_fit"]
    with (gzip.open if timeline.suffix == ".gz" else open)(timeline, "rt") as stream:
        rows = list(csv.DictReader(stream))

    def cols(keys):
        return np.array([[float(r[k]) if r[k] else np.nan for k in keys] for r in rows])

    t = cols(["seconds_from_first_pose"]).ravel()
    xyz = [cols([s + "_candidate_floor_" + a + "_m" for a in "xyz"]) for s in SIDES]
    rot = [
        Rotation.from_quat(cols([s + "_raw_floor_q" + a for a in "xyzw"]))
        for s in SIDES
    ]
    force = cols([s + "_tip_" + pad + "_force_N" for s in SIDES for pad in SIDES])
    left_loaded = force[:, :2].min(axis=1) > f["left_min_tip_force_N"]
    both = left_loaded & (force[:, 2:].min(axis=1) > f["right_min_tip_force_N"])
    consecutive = f["first_grasp_min_pose_rows"]
    onsets = np.flatnonzero(
        np.convolve(left_loaded.astype(int), np.ones(consecutive), "valid")
        == consecutive
    )
    if not len(onsets):
        raise ValueError("No sustained bilateral load on left tool")
    ref = onsets[0]
    left_grip_to_cap = (
        rot[0][ref]
        .inv()
        .apply([0, 0, f["assumed_cap_height_m"] - fixture["bottle_grasp_height_m"]])
    )
    prior = np.r_[
        f["prior_tracker_to_grasp_local_m"]["left"] + left_grip_to_cap,
        f["prior_tracker_to_grasp_local_m"]["right"],
    ]
    # A common contact point expressed in the two tracker frames has the same world XYZ.
    A = np.concatenate([rot[0].as_matrix(), -rot[1].as_matrix()], axis=2)
    b = xyz[1] - xyz[0]

    def interval(span):
        return np.flatnonzero(both & (t >= span[0]) & (t <= span[1]))[:: f["stride"]]

    train, check = interval(f["fit_window_s"]), interval(f["second_window_s"])
    if len(train) < 6 or len(check) < 6:
        raise ValueError("Insufficient paired contact observations")
    mat = A[train].reshape(-1, 6)
    if np.linalg.matrix_rank(mat) < 6:
        raise ValueError("Insufficient wrist excitation to estimate offsets")
    target = b[train].ravel()
    v = least_squares(
        lambda x: np.r_[mat @ x - target, f["prior_weight"] * (x - prior)],
        prior,
        loss="soft_l1",
        f_scale=0.008,
    ).x

    def residual(x, ix):
        mm = np.linalg.norm(A[ix] @ x - b[ix], axis=1) * 1000
        return dict(
            count=len(ix),
            median_mm=float(np.median(mm)),
            p95_mm=float(np.percentile(mm, 95)),
        )

    return dict(
        position_reference_time_s=float(t[ref]),
        tracker_to_grasp_local_m={
            "left": (v[:3] - left_grip_to_cap).tolist(),
            "right": v[3:].tolist(),
        },
        fit_prior=residual(prior, train),
        fit_estimate=residual(v, train),
        second_interval_prior=residual(prior, check),
        second_interval_estimate=residual(v, check),
        design_matrix_singular_values=np.linalg.svd(mat, compute_uv=False).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timeline", required=True, type=Path)
    p.add_argument("--fixture", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    out = fit(args.timeline, json.loads(args.fixture.read_text()))
    args.out.write_text(json.dumps(out, indent=2) + "\n")
