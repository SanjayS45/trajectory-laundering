import os

import numpy as np
import pytest

from trajlaunder import so100

ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data",
                    "jenga_v2")
REST_Q = np.array([0.06, -1.571, 1.379, 1.498, -0.011, -0.106])


def test_fk_rotations_orthonormal():
    rng = np.random.default_rng(0)
    lo, hi = so100.JOINT_LIMITS[:, 0], so100.JOINT_LIMITS[:, 1]
    q = rng.uniform(lo, hi, size=(200, 6))
    T = so100.fk_tcp(q)
    R = T[:, :3, :3]
    assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(R), 1.0, atol=1e-9)
    assert np.allclose(T[:, 3], [0, 0, 0, 1])


def test_fk_zero_pose_is_arm_stretched_forward():
    T = so100.fk_tcp(np.zeros(6))[0]
    p = T[:3, 3]
    # Horizontal forward reach ~0.35 m at ~0.24 m height, centred in y.
    assert 0.33 < p[0] < 0.38 and abs(p[1]) < 0.02 and 0.22 < p[2] < 0.26
    # Tool approach axis points forward.
    assert T[:3, 2] @ [1, 0, 0] > 0.99


def test_fk_rest_pose_folded_above_table():
    p = so100.fk_tcp(REST_Q)[0][:3, 3]
    assert 0.0 < p[2] < 0.05          # just above the table
    assert 0.06 < p[0] < 0.14         # in front of the pan axis
    assert abs(p[1]) < 0.03


def test_pan_rotates_about_vertical():
    q = np.zeros(6)
    q[0] = 0.5
    p0 = so100.fk_tcp(np.zeros(6))[0][:3, 3]
    p1 = so100.fk_tcp(q)[0][:3, 3]
    assert np.isclose(p0[2], p1[2], atol=1e-6)
    assert np.isclose(np.linalg.norm(p0[:2]), np.linalg.norm(p1[:2]),
                      atol=1e-6)
    assert p1[1] > 0  # positive pan turns left (+y)


def test_gripper_gap_range():
    g = so100.gripper_gap([0.0, 1.5])
    assert g[0] < 0.01
    assert 0.09 < g[1] < 0.13
    assert np.all(np.diff(so100.gripper_gap(np.linspace(0, 1.5, 20))) > 0)


def test_segment_push_synthetic():
    fps = 30.0
    t = np.arange(0, 8, 1 / fps)
    P = np.zeros((len(t), 3))
    P[:, 2] = 0.12
    # rest -> fast approach to x=0.30 by t=2 -> creep to 0.38 by t=5 -> back
    P[:, 0] = np.interp(t, [0, 1, 2, 5, 6, 8], [0.1, 0.1, 0.30, 0.38, 0.2,
                                                0.1])
    grip = np.where((t > 1.8) & (t < 6.2), 0.1, 0.005)
    seg = so100.segment_push(P, fps, grip)
    assert seg["found"]
    assert abs(seg["push_depth_m"] - 0.08) < 0.012
    assert seg["push_dir"][0] > 0.99
    assert abs(t[seg["i_start"]] - 2.0) < 0.35
    assert abs(t[seg["i_end"]] - 5.0) < 0.2


needs_data = pytest.mark.skipif(not so100.have_data(ROOT),
                                reason="jenga_v2 data not downloaded")


@pytest.fixture(scope="module")
def episodes():
    return so100.load_jenga_v2(ROOT)


@needs_data
def test_loader_returns_61_episodes(episodes):
    assert len(episodes) == 61
    for ep in episodes:
        assert ep.poses.shape == (len(ep), 4, 4)
        assert ep.grip.shape == (len(ep),)
        assert ep.meta["robot"] == "so100"
        assert ep.meta["fps"] == 30.0
        assert abs(ep.nominal_rate() - 30.0) < 0.1
        assert ep.meta["contact_pose"].shape == (4, 4)


@needs_data
def test_episodes_start_at_rest_and_work_in_front(episodes):
    for ep in episodes:
        p0 = ep.positions[0]
        assert p0[2] < 0.08 and p0[0] < 0.2
        # All TCP points above the table and in front of the base.
        assert ep.positions[:, 2].min() > -0.01
        assert ep.positions[:, 0].max() > 0.3


@needs_data
def test_push_found_in_most_episodes(episodes):
    found = [ep for ep in episodes if ep.meta["push_found"]]
    assert len(found) >= 0.9 * len(episodes)
    dirs = np.array([ep.meta["push_dir"] for ep in found])
    # Pushes go forward, away from the base.
    assert np.mean(dirs[:, 0] > 0.5) > 0.9
    depths = np.array([ep.meta["push_depth_m"] for ep in found])
    assert 0.03 < np.median(depths) < 0.15
    for ep in found:
        s, e = ep.meta["push_segment"]
        assert 0 <= s < e < len(ep)
