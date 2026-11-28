"""Regression tests on real GenRobot recordings.

Each assertion pins down a behaviour that synthetic data never exercised and
real data exposed. Skipped when the recordings are absent (fetch them with
``run_real.py --download``); the 40 MB DAS sample and Gen-EgoData are both
public and ungated.
"""

import os

import numpy as np
import pytest

from trajlaunder import gates, genrobot, pipeline
from trajlaunder.robot import Robot

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "genrobot")


def _load(name):
    path = os.path.join(DATA, name + ".mcap")
    if not os.path.exists(path):
        pytest.skip(f"{name}.mcap not downloaded")
    return genrobot.load_mcap(path)


def test_loader_decodes_pose_stream():
    ep = _load("das_sample")
    assert len(ep) > 400
    assert abs(ep.nominal_rate() - 30.0) < 0.5
    R = ep.rotations
    assert np.allclose(np.einsum("nij,nkj->nik", R, R), np.eye(3), atol=1e-6)
    assert ep.meta["has_gripper"] is False


def test_absent_gripper_is_not_a_broken_gripper():
    """No gripper channel must not read as 100% NaN."""
    rep = gates.evaluate(_load("das_sample"))
    for r in rep.results:
        if r.name.startswith("grip") or r.name == "causal_lag":
            assert r.verdict == gates.PASS
            assert r.detail.get("available") is False


def test_das_rig_tool_frame_is_corrected():
    """DAS records an IMU-style frame (z up); after correction z is forward."""
    ep = _load("das_sample")
    z = ep.rotations[:, :, 2].mean(axis=0)
    assert abs(z[2]) < 0.3 and np.linalg.norm(z[:2]) > 0.9


def test_smooth_wrist_turn_is_not_a_discontinuity():
    """A fast but smooth rotation once scored 12.5 sigma on a slow demo."""
    assert gates.evaluate(_load("ego_organize_utensils")).verdict == gates.PASS


def test_vio_startup_transient_is_trimmed_not_rejected():
    out = pipeline.process(_load("ego_fold_pants"), Robot(), do_retarget=False)
    assert out.bucket == pipeline.REPAIRED
    assert any(r["action"] == "trim_boundary" for r in out.repairs)


@pytest.mark.parametrize("name", ["das_sample", "ego_fold_clothes_0"])
def test_real_demo_retargets_fully(name):
    out = pipeline.process(_load(name), Robot())
    assert out.bucket != pipeline.REJECT
    rt = next(r for r in out.retargets if r.ok)
    assert rt.metrics["feasible_frac"] == 1.0
