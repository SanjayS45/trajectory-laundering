"""SO(3)/SE(3) utilities.

Everything downstream treats a trajectory as a sequence of rigid-body poses, so
the correctness of this module is load-bearing. The one rule that matters: never
operate on rotation components independently. Interpolate, average, difference
and filter rotations on the manifold (via the log/exp maps) or they denormalize
and the motion warps.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------
# so(3) / SO(3)
# --------------------------------------------------------------------------

def hat(w: np.ndarray) -> np.ndarray:
    """Map a 3-vector to its skew-symmetric matrix."""
    wx, wy, wz = w
    return np.array([[0.0, -wz, wy],
                     [wz, 0.0, -wx],
                     [-wy, wx, 0.0]])


def vee(W: np.ndarray) -> np.ndarray:
    """Inverse of :func:`hat`."""
    return np.array([W[2, 1], W[0, 2], W[1, 0]])


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Rodrigues' formula: rotation vector -> rotation matrix."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-9:
        W = hat(w)
        return np.eye(3) + W + 0.5 * W @ W
    axis = w / theta
    W = hat(axis)
    return np.eye(3) + np.sin(theta) * W + (1.0 - np.cos(theta)) * (W @ W)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector. Branch-safe near 0 and pi."""
    c = (np.trace(R) - 1.0) / 2.0
    c = float(np.clip(c, -1.0, 1.0))
    theta = float(np.arccos(c))

    if theta < 1e-9:
        return vee(0.5 * (R - R.T))

    if np.pi - theta < 1e-6:
        # Near pi the skew part vanishes; recover the axis from R + I.
        A = 0.5 * (R + np.eye(3))
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        k = int(np.argmax(axis))
        if axis[k] < 1e-9:
            return np.zeros(3)
        for i in range(3):
            if i != k:
                axis[i] = np.copysign(axis[i], A[k, i])
        axis = axis / np.linalg.norm(axis)
        return theta * axis

    return theta / (2.0 * np.sin(theta)) * vee(R - R.T)


def geodesic_angle(R1: np.ndarray, R2: np.ndarray) -> float:
    """Angle of the relative rotation, in radians. The right metric on SO(3)."""
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def orthonormalize(R: np.ndarray) -> np.ndarray:
    """Project a near-rotation onto SO(3) (closest in Frobenius norm)."""
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U = U.copy()
        U[:, -1] *= -1.0
        Rn = U @ Vt
    return Rn


# --------------------------------------------------------------------------
# SE(3)
# --------------------------------------------------------------------------

def make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def split_T(T: np.ndarray):
    return T[:3, :3], T[:3, 3]


def inv_T(T: np.ndarray) -> np.ndarray:
    R, p = split_T(T)
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ p
    return Ti


def adjoint(T: np.ndarray) -> np.ndarray:
    """6x6 adjoint, ordered [omega; v] to match our Jacobian convention."""
    R, p = split_T(T)
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, :3] = hat(p) @ R
    A[3:, 3:] = R
    return A


def exp_se3(xi: np.ndarray) -> np.ndarray:
    """Twist [omega; v] -> homogeneous transform."""
    w, v = xi[:3], xi[3:]
    theta = float(np.linalg.norm(w))
    R = exp_so3(w)
    if theta < 1e-9:
        return make_T(R, v)
    W = hat(w / theta)
    V = (np.eye(3) * theta
         + (1.0 - np.cos(theta)) * W
         + (theta - np.sin(theta)) * (W @ W)) / theta
    return make_T(R, V @ v)


def log_se3(T: np.ndarray) -> np.ndarray:
    """Homogeneous transform -> twist [omega; v]."""
    R, p = split_T(T)
    w = log_so3(R)
    theta = float(np.linalg.norm(w))
    if theta < 1e-9:
        return np.concatenate([w, p])
    W = hat(w / theta)
    Vinv = (np.eye(3) / theta
            - 0.5 * W
            + (1.0 / theta - 0.5 / np.tan(theta / 2.0)) * (W @ W))
    return np.concatenate([w, Vinv @ p * theta])


# --------------------------------------------------------------------------
# Interpolation
# --------------------------------------------------------------------------

def slerp(R0: np.ndarray, R1: np.ndarray, u: float) -> np.ndarray:
    """Geodesic interpolation on SO(3). u in [0, 1]."""
    return R0 @ exp_so3(u * log_so3(R0.T @ R1))


def interp_T(T0: np.ndarray, T1: np.ndarray, u: float) -> np.ndarray:
    """SLERP the rotation, lerp the translation.

    Deliberately *not* the SE(3) screw geodesic: for manipulation we want the
    tool to travel in a straight line, not a helix.
    """
    R0, p0 = split_T(T0)
    R1, p1 = split_T(T1)
    return make_T(slerp(R0, R1, u), (1.0 - u) * p0 + u * p1)


def min_jerk_scaling(u):
    """Quintic min-jerk easing: zero velocity and acceleration at both ends."""
    u = np.clip(u, 0.0, 1.0)
    return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


def resample_poses(times: np.ndarray, poses: np.ndarray,
                   new_times: np.ndarray) -> np.ndarray:
    """Resample an SE(3) sequence onto a new time base."""
    n = len(new_times)
    out = np.zeros((n, 4, 4))
    if len(times) == 1:
        out[:] = poses[0]
        return out
    idx = np.searchsorted(times, new_times, side="right") - 1
    idx = np.clip(idx, 0, len(times) - 2)
    for k in range(n):
        i = int(idx[k])
        span = times[i + 1] - times[i]
        u = 0.0 if span <= EPS else (new_times[k] - times[i]) / span
        out[k] = interp_T(poses[i], poses[i + 1], float(np.clip(u, 0.0, 1.0)))
    return out


# --------------------------------------------------------------------------
# Trajectory-level helpers
# --------------------------------------------------------------------------

def pose_deltas(poses: np.ndarray):
    """Per-step translation distance and rotation geodesic angle.

    Returns two arrays of length N-1. These two signals drive the continuity
    gate, which is the highest-yield detector of SLAM relocalization jumps.
    """
    n = len(poses)
    dp = np.zeros(max(n - 1, 0))
    dr = np.zeros(max(n - 1, 0))
    for i in range(n - 1):
        dp[i] = np.linalg.norm(poses[i + 1][:3, 3] - poses[i][:3, 3])
        dr[i] = geodesic_angle(poses[i][:3, :3], poses[i + 1][:3, :3])
    return dp, dr


def rotations_to_tangent(Rs: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    """Express a rotation sequence in the tangent space at ``R_ref``.

    Lets us run ordinary vector-space filters on rotation data without ever
    denormalizing it, provided the excursion from the reference stays well
    below pi. Callers iterate with an updated reference when it does not.
    """
    return np.array([log_so3(R_ref.T @ R) for R in Rs])


def tangent_to_rotations(xs: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rotations_to_tangent`."""
    return np.array([R_ref @ exp_so3(x) for x in xs])
