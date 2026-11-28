"""Verify the SE(3) math and the arm kinematics against finite differences.

The Jacobian check is the important one: a sign or ordering error there is
invisible in FK, silently degrades IK convergence, and would be mistaken for a
retargeting bug three modules downstream.
"""

import numpy as np

from trajlaunder import se3
from trajlaunder.robot import Robot, home_q


def test_so3_exp_log_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        w = rng.normal(size=3)
        w = w / np.linalg.norm(w) * rng.uniform(0, np.pi - 1e-3)
        R = se3.exp_so3(w)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-10)
        assert np.allclose(se3.log_so3(R), w, atol=1e-8)


def test_so3_log_near_pi():
    """The branch most implementations get wrong."""
    for axis in np.eye(3):
        for theta in (np.pi - 1e-7, np.pi - 1e-9):
            R = se3.exp_so3(axis * theta)
            w = se3.log_so3(R)
            assert np.isclose(np.linalg.norm(w), theta, atol=1e-5)
            # Axis may be recovered with either sign at exactly pi.
            assert np.allclose(np.abs(w / np.linalg.norm(w)), np.abs(axis),
                               atol=1e-4)


def test_se3_exp_log_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(200):
        xi = rng.normal(size=6)
        xi[:3] = xi[:3] / max(np.linalg.norm(xi[:3]), 1e-9) * rng.uniform(0, 3.0)
        T = se3.exp_se3(xi)
        assert np.allclose(se3.log_se3(T), xi, atol=1e-7)


def test_inv_and_adjoint():
    rng = np.random.default_rng(2)
    for _ in range(50):
        T = se3.exp_se3(rng.normal(size=6))
        assert np.allclose(T @ se3.inv_T(T), np.eye(4), atol=1e-10)
        A = se3.adjoint(T)
        assert A.shape == (6, 6)


def test_slerp_endpoints_and_midpoint():
    rng = np.random.default_rng(3)
    R0 = se3.exp_so3(rng.normal(size=3))
    R1 = se3.exp_so3(rng.normal(size=3))
    assert np.allclose(se3.slerp(R0, R1, 0.0), R0, atol=1e-12)
    assert np.allclose(se3.slerp(R0, R1, 1.0), R1, atol=1e-10)
    Rm = se3.slerp(R0, R1, 0.5)
    # Midpoint is equidistant along the geodesic.
    assert np.isclose(se3.geodesic_angle(R0, Rm),
                      se3.geodesic_angle(Rm, R1), atol=1e-9)


def test_fk_shapes_and_orthonormal():
    r = Robot()
    rng = np.random.default_rng(4)
    for _ in range(50):
        q = rng.uniform(r.q_min, r.q_max)
        T = r.fk(q)
        assert T.shape == (4, 4)
        R = T[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-10)


def test_jacobian_matches_finite_difference():
    """The load-bearing test: analytic Jacobian vs numerical derivative."""
    r = Robot()
    rng = np.random.default_rng(5)
    h = 1e-6
    for _ in range(25):
        q = rng.uniform(r.q_min + 0.2, r.q_max - 0.2)
        J = r.jacobian(q)
        T0 = r.fk(q)
        for i in range(r.n):
            dq = np.zeros(r.n)
            dq[i] = h
            T1 = r.fk(q + dq)
            # Linear velocity column.
            v_num = (T1[:3, 3] - T0[:3, 3]) / h
            assert np.allclose(J[3:, i], v_num, atol=1e-4), f"lin col {i}"
            # Angular velocity column: world-frame log of the relative rotation.
            dR = T1[:3, :3] @ T0[:3, :3].T
            w_num = se3.log_so3(dR) / h
            assert np.allclose(J[:3, i], w_num, atol=1e-4), f"ang col {i}"


def test_ik_recovers_known_configurations():
    """Round-trip: FK a random q, then ask IK to find it again."""
    r = Robot()
    rng = np.random.default_rng(6)
    solved = 0
    trials = 40
    for _ in range(trials):
        q_true = rng.uniform(r.q_min + 0.3, r.q_max - 0.3)
        T = r.fk(q_true)
        q0 = q_true + rng.normal(scale=0.25, size=r.n)
        q0 = np.clip(q0, r.q_min, r.q_max)
        q, ok, info = r.ik(T, q0)
        if ok:
            solved += 1
            assert info["pos_err"] < 1e-3
            assert np.allclose(r.fk(q)[:3, 3], T[:3, 3], atol=1e-3)
    # Seeded near the true solution, convergence should be near-universal.
    assert solved >= int(0.9 * trials), f"only {solved}/{trials} converged"


def test_manipulability_drops_at_singularity():
    r = Robot()
    good = r.manipulability(home_q())
    # Fully extended elbow is a classic singular configuration.
    singular = r.manipulability(np.array([0.0, -np.pi / 2, 0.0, 0.0, 0.0, 0.0]))
    assert good > singular
    assert good > 0.0
