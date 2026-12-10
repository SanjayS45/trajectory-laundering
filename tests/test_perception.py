"""Head-camera perception: frame conventions, camera pose, marker -> tower pose.

The simulated tests build one HexSim (module fixture, ~1-2 min) and check the
perception module against MuJoCo ground truth. Run under the deploy venv:
    OMP_NUM_THREADS=1 external/hexfellow-deploy-106/.venv/bin/python -m pytest tests/test_perception.py
"""

import numpy as np
import pytest

from trajlaunder import perception as P


# ----------------------------------------------------------------------
# Pure frame-convention tests (no sim)
# ----------------------------------------------------------------------

def test_mujoco_to_optical_conversion():
    # A MuJoCo camera with identity orientation looks along world -z, y up.
    R_opt = P.mujoco_cam_to_optical(np.eye(3))
    assert np.allclose(R_opt[:, 2], [0, 0, -1])   # optical z = viewing direction
    assert np.allclose(R_opt[:, 1], [0, -1, 0])   # optical y = image down = -MuJoCo y
    assert np.allclose(R_opt[:, 0], [1, 0, 0])
    assert np.isclose(np.linalg.det(R_opt), 1.0)
    R = P.rotvec_to_R([0.3, -0.2, 0.9])
    assert np.allclose(P.optical_to_mujoco_cam(P.mujoco_cam_to_optical(R)), R)
    # A point straight ahead of the MuJoCo camera projects to the principal point.
    K = np.array([[300.0, 0, 320], [0, 300, 180], [0, 0, 1]])
    T = P.make_T(P.mujoco_cam_to_optical(R), [0.1, 0.2, 1.0])
    ahead = T[:3, 3] + R @ np.array([0, 0, -0.7])          # MuJoCo -z
    up = T[:3, 3] + R @ np.array([0, 0.1, -0.7])           # MuJoCo +y -> image up
    uv = P.project(np.vstack([ahead, up]), T, K)
    assert np.allclose(uv[0], [320, 180])
    assert uv[1, 1] < 180


def test_planar_fit_and_no_marker():
    a = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], float)
    yaw, t = P._fit_planar_rigid(a, a @ P.rot_z(0.3)[:2, :2].T + [2, 3])
    assert np.isclose(yaw, 0.3) and np.allclose(t, [2, 3])
    K = np.array([[300.0, 0, 320], [0, 300, 180], [0, 0, 1]])
    blank = np.full((360, 640, 3), 128, np.uint8)
    assert P.detect_marker(blank, K) is None
    T, info = P.estimate_tower_pose(blank, K, np.eye(4))
    assert T is None and not info["detected"]


def test_disturbance_from_depth():
    a = np.full((50, 50), 0.8, np.float32)
    b = a.copy()
    b[10:20, 10:20] -= 0.01
    roi = np.zeros_like(a, bool)
    roi[5:40, 5:40] = True
    assert P.tower_disturbance(a, b, roi)["disturbed"]
    assert not P.tower_disturbance(a, a + 0.001, roi)["disturbed"]
    assert not P.tower_disturbance(a, b, roi, ignore=b < 0.8)["disturbed"]


# ----------------------------------------------------------------------
# Simulated tests
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def sim():
    from trajlaunder.hexsim import HexSim, WorldParams
    w = WorldParams(tower_xy=(0.47, 0.02), tower_yaw=np.radians(6.0),
                    marker_offset=(0.0, 0.11))
    with HexSim(world=w) as s:
        s.idle(0.5)
        yield s


def _gt_tower_in_base(sim):
    w = sim.world
    T_world = P.make_T(P.rot_z(w.tower_yaw), [*w.tower_xy, w.table_top_z])
    return np.linalg.inv(P.body_pose(sim.model, sim.data, "mobile_base")) @ T_world


def test_camera_pose_matches_mujoco(sim):
    """FK camera pose == MuJoCo 'policy_rgb' pose, at several lift heights."""
    m, d, mj = sim.model, sim.data, sim.plant.mj
    lift = m.joint(P.LIFT_JOINT).qposadr[0]
    q0 = d.qpos.copy()
    try:
        for h in (None, 0.10, 0.30, 0.42):
            if h is not None:
                d.qpos[lift] = h
                mj.mj_forward(m, d)
            jp = sim.plant.read()["joint_positions"] if h is None else {P.LIFT_JOINT: h}
            if h is not None:
                jp = dict(sim.plant.read()["joint_positions"], **jp)
            T_fk = P.camera_pose_in_base(jp)
            T_mj = P.mujoco_camera_pose(m, d)
            assert np.linalg.norm(T_fk[:3, 3] - T_mj[:3, 3]) < 1e-3
            assert P.rot_angle_deg(T_fk[:3, :3].T @ T_mj[:3, :3]) < 0.1
    finally:
        d.qpos[:] = q0
        mj.mj_forward(m, d)


def test_marker_corners_and_axes(sim):
    """Detected corners land on the projected ground-truth plate corners, in
    ArUco order (checks the optical conversion, K and R_TOWER_MARKER)."""
    w = sim.world
    img = sim.render_head()
    K = sim.plant.scene.camera_k
    T_cam = P.mujoco_camera_pose(sim.model, sim.data, base_body=None)  # world frame
    T_plate = P.body_pose(sim.model, sim.data, "entity_tower_marker")
    T_wm = T_plate @ P.make_T(P.R_TOWER_MARKER, [0, 0, 0.0005])
    obj = P.marker_object_points(w.marker_size)
    uv_gt = P.project(obj @ T_wm[:3, :3].T + T_wm[:3, 3], T_cam, K)
    corners = P.find_marker_corners(img, w.marker_id)
    assert corners is not None
    assert np.max(np.linalg.norm(corners - uv_gt, axis=1)) < 1.0


def test_detect_marker_pnp(sim):
    w = sim.world
    img = sim.render_head()
    K = sim.plant.scene.camera_k
    T_cm = P.detect_marker(img, K, marker_size=w.marker_size, marker_id=w.marker_id)
    assert T_cm is not None
    T_cam = P.mujoco_camera_pose(sim.model, sim.data, base_body=None)
    T_wm = T_cam @ T_cm
    T_plate = P.body_pose(sim.model, sim.data, "entity_tower_marker")
    # A ~27 px marker: PnP depth is weak (a few cm); orientation is decent.
    assert np.linalg.norm(T_wm[:3, 3] - T_plate[:3, 3]) < 0.06
    assert P.rot_angle_deg(T_plate[:3, :3].T @ T_wm[:3, :3]) < 5.0


def test_estimate_tower_pose(sim):
    w = sim.world
    img = sim.render_head()
    K = sim.plant.scene.camera_k
    T_base_cam = P.camera_pose_in_base(sim.plant.read()["joint_positions"])
    T, info = P.estimate_tower_pose(img, K, T_base_cam, marker_offset=w.marker_offset,
                                    marker_size=w.marker_size, marker_id=w.marker_id,
                                    table_z=w.table_top_z)
    assert T is not None and info["detected"]
    gt = _gt_tower_in_base(sim)
    assert np.linalg.norm(T[:2, 3] - gt[:2, 3]) < 0.003
    # 1 deg (the nominal study averages 0.69 deg). Over the 75 mm block, 1 deg
    # of yaw moves the poker tip 1.3 mm sideways, inside the 2 mm lateral clip.
    assert abs(np.degrees(P.wrap(P.yaw_of(T[:3, :3]) - P.yaw_of(gt[:3, :3])))) < 1.0
    assert np.isclose(T[2, 3], w.table_top_z)
    assert info["reproj_err_px"] < 1.0 and info["tilt_deg"] < 10


def test_tower_disturbance_sim(sim):
    w = sim.world
    K = sim.plant.scene.camera_k
    m, d, mj = sim.model, sim.data, sim.plant.mj
    T_base_cam = P.camera_pose_in_base(sim.plant.read()["joint_positions"])
    roi = P.tower_roi_mask(_gt_tower_in_base(sim), T_base_cam, K,
                           sim.plant.scene.camera_size_wh, w.n_layers)
    d0 = sim.render_head(depth=True)
    assert not P.tower_disturbance(d0, sim.render_head(depth=True), roi)["disturbed"]
    q0 = d.qpos.copy()
    try:
        name = f"block_{w.n_layers - 1}_1"
        qa = m.joint("entity_tower_" + name + "_free").qposadr[0]
        d.qpos[qa:qa + 3] += [0.0, 0.03, 0.0]      # top-middle block pushed 3 cm
        mj.mj_forward(m, d)
        assert P.tower_disturbance(d0, sim.render_head(depth=True), roi)["disturbed"]
    finally:
        d.qpos[:] = q0
        mj.mj_forward(m, d)
