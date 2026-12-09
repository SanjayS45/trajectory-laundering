"""Bottle-anchored targets (anchor.py): pure maths, no robot."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from maver_mac import anchor, replay


def _traj(n=1000, rate=50.):
    """20 s of recording at 1x: both hands still, then a 10 cm sideways sweep of the right hand from 12 s."""
    t = np.arange(n) / rate
    pos = {"left": np.tile([.4, .3, 1.], (n, 1)), "right": np.tile([.4, -.3, 1.2], (n, 1))}
    pos["right"][:, 1] += np.clip(t - 12., 0, 1) * .1
    quat = {s: np.tile(Rotation.from_euler("z", 30, degrees=True).as_quat(), (n, 1)) for s in replay.SIDES}
    zero = {s: np.zeros(n) for s in replay.SIDES}
    return replay.Trajectory(meta=dict(slowdown=1., rate_hz=rate), t_replay=t, t_rec=t, pos=pos, quat=quat,
                             opening=zero, shear=dict(zero))


def test_handheld_axes_are_rotations():
    for s in replay.SIDES:
        R = anchor.HANDHELD[s]["R_ctrl_G"]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.)


def test_tcp_from_pad_round_trip():
    mount = anchor.RobotMount(pad_z_m=.07)
    R_pad = Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix()
    p_pad = np.array([.4, .1, .7])
    R_tcp, p_tcp = mount.tcp_from_pad(R_pad, p_pad)
    assert np.allclose(R_tcp @ mount.R_tcp_G, R_pad)                       # G seen from the base, through the TCP
    assert np.allclose(p_tcp + R_tcp @ [0, 0, .07], p_pad)                 # the pad is 7 cm out along TCP z
    # the default mount: the gripper points along TCP z
    assert np.allclose(mount.R_tcp_G @ [1, 0, 0], [0, 0, 1])


def test_each_hand_lands_on_its_own_contact():
    traj = _traj()
    place = anchor.Placement(cap_m=(.45, 0., .75), hold_below_cap_m=.12, yaw_deg=20.)
    _, pads = anchor.anchored_targets(traj, place, anchor.RobotMount(), contact_s={"right": (7, 11), "left": (4, 20)})
    k_r = (traj.t_rec >= 7) & (traj.t_rec <= 11)
    assert np.allclose(np.median(pads["right"][1][k_r], axis=0), [.45, 0., .75], atol=1e-9)
    k_l = (traj.t_rec >= 4) & (traj.t_rec <= 20)
    assert np.allclose(np.median(pads["left"][1][k_l], axis=0), [.45, 0., .63], atol=1e-9)
    # the right hand's later 10 cm sweep is kept, turned by the scene yaw
    sweep = pads["right"][1][-1] - pads["right"][1][int(11.5 * 50)]
    assert np.allclose(sweep, Rotation.from_euler("z", 20, degrees=True).apply([0, .1, 0]), atol=1e-9)
    # yaw turns the gripper directions too, never tilts them
    R0 = anchor.recorded_pads(traj)["left"][0][0]
    assert np.allclose(pads["left"][0][0][2] , (Rotation.from_euler("z", 20, degrees=True).as_matrix() @ R0)[2])


def test_window_targets_match_the_full_path():
    traj = _traj()
    place, mount = anchor.Placement(cap_m=(.45, 0., .75)), anchor.RobotMount(pad_z_m=.05)
    full, _ = anchor.anchored_targets(traj, place, mount)
    part, _ = anchor.anchored_targets(traj, place, mount, 300, 600)
    for s in replay.SIDES:
        assert np.allclose(part[s][0], full[s][0][300:600]) and np.allclose(part[s][1], full[s][1][300:600])


def test_reach_solves_a_pose_the_arm_already_has():
    reach = anchor.Reach()
    for s in replay.SIDES:
        pose = reach.fk(reach.q0, s)
        q, em, er = reach.solve(s, pose.translation + [0., 0., .03], pose.rotation, reach.q0)
        assert em < .002 and er < np.radians(1)
        far = reach.solve(s, pose.translation + [2., 0., 0.], pose.rotation, reach.q0)
        assert far[1] > .5                                                 # 2 m away: unreachable


def test_reach_seeds_from_the_real_posture():
    reach = anchor.Reach()
    joints = {"maver_x4_asm_7_urdf_SLDASM2_joint_5": 0.1809, "not_a_joint": 1.0}
    reach.seed(joints)
    m = reach.kin.model
    assert reach.q0[m.joints[m.getJointId("maver_x4_asm_7_urdf_SLDASM2_joint_5")].idx_q] == 0.1809
