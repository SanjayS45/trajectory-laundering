"""Bottle vision geometry, tested with synthetic stereo images whose answer is known exactly (no camera needed)."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from maver_mac import vision  # noqa: E402

LIFT = 0.422


def _render(K, P, T_cam_tag, side, marker, size=vision.SIZE):
    """Draw the marker into a blank image of a pinhole camera P (3x4) seeing the tag at T_cam_tag."""
    h = side / 2
    tag_pts = np.array([[-h, h, 0, 1], [h, h, 0, 1], [h, -h, 0, 1], [-h, -h, 0, 1]], float).T
    cam = T_cam_tag @ tag_pts
    uv = P @ cam
    uv = (uv[:2] / uv[2]).T.astype(np.float32)
    m = marker.shape[0]
    src = np.array([[0, 0], [m, 0], [m, m], [0, m]], np.float32)
    H = cv2.getPerspectiveTransform(src, uv)
    img = np.full((size[1], size[0]), 255, np.uint8)
    warped = cv2.warpPerspective(marker, H, size, borderValue=255)
    img = np.minimum(img, warped)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), uv


class _Rectified:
    """Wraps a real Stereo but takes already-rectified (left, right) pairs as 'frames'."""
    def __init__(self, stereo):
        self.s, self.K = stereo, stereo.K

    def rectify(self, pair):
        return pair

    def triangulate(self, a, b):
        return self.s.triangulate(a, b)


def _sheet_pose(x, y, z, yaw_deg):
    """Tag lying flat on the table (z out of the print = up), its +y (page up) turned yaw_deg from the robot's +x, so
    its +x (towards the bottle circle) points to the robot's right when yaw is 0."""
    a = np.radians(yaw_deg)
    yax = np.array([np.cos(a), np.sin(a), 0.])
    zax = np.array([0, 0, 1.])
    xax = np.cross(yax, zax)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([xax, yax, zax])
    T[:3, 3] = [x, y, z]
    return T


@pytest.fixture(scope="module")
def stereo():
    return vision.Stereo()


@pytest.mark.parametrize("x,y,z,yaw", [(0.44, 0.13, 0.78, 0.), (0.47, 0.05, 0.80, 15.), (0.52, 0.18, 0.74, -10.)])
def test_sheet_tag_and_bottle_recovered_in_the_base_frame(stereo, x, y, z, yaw):
    T_base_cam = vision.T_base_from_camera(LIFT)
    T_base_tag = _sheet_pose(x, y, z, yaw)
    T_cam_tag = np.linalg.inv(T_base_cam) @ T_base_tag
    marker = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, vision.DICTIONARY)), vision.SHEET_TAG_ID, 400)
    left, _ = _render(stereo.K, stereo.P1, T_cam_tag, vision.SHEET_TAG_M, marker)
    right, _ = _render(stereo.K, stereo.P2, T_cam_tag, vision.SHEET_TAG_M, marker)
    obs = vision.observe_tag([(left, right)] * 3, _Rectified(stereo), T_base_cam)
    assert np.linalg.norm(obs.centre_base - [x, y, z]) < 0.004            # stereo, size-free
    assert np.linalg.norm(obs.centre_pnp_base - [x, y, z]) < 0.006        # single-camera check, nominal size
    assert abs(obs.side_stereo_m - vision.SHEET_TAG_M) < 0.002
    assert np.degrees(np.arccos(obs.R_base_tag[2, 2])) < 2.                 # flat
    cap, table_z, tilt = vision.bottle_from_sheet(obs, 0.195)
    foot = np.array([x, y]) + vision.SHEET_BOTTLE_OFFSET_M * T_base_tag[:2, 0]
    assert np.linalg.norm(cap[:2] - foot) < 0.006
    assert abs(table_z - z) < 0.004 and abs(cap[2] - (z + 0.195)) < 0.004 and tilt < 2.


def test_camera_pose_matches_the_robot_cad_within_5cm_and_5deg():
    """The head calibration composed with the URDF lift chain must agree with the URDF's own CAD camera frame."""
    import pinocchio as pin
    T = vision.T_base_from_camera(LIFT)
    m = pin.buildModelFromUrdf(str(vision.URDF))
    d = m.createData()
    q = pin.neutral(m)
    q[m.joints[m.getJointId(vision.LIFT_JOINT)].idx_q] = LIFT
    pin.forwardKinematics(m, d, q)
    pin.updateFramePlacements(m, d)
    C = d.oMf[m.getFrameId("zed_left_camera_frame_optical")].homogeneous
    assert np.linalg.norm(T[:3, 3] - C[:3, 3]) < 0.05
    assert np.degrees(np.arccos(np.clip(T[:3, 2] @ C[:3, 2], -1, 1))) < 5.   # optical axes (3.3 deg on 12/09)


def test_lift_moves_the_camera_straight_up():
    a, b = vision.T_base_from_camera(0.30), vision.T_base_from_camera(0.40)
    assert np.allclose(b[:3, 3] - a[:3, 3], [0, 0, 0.10], atol=1e-9)
    assert np.allclose(a[:3, :3], b[:3, :3])


def test_rectified_intrinsics_are_the_head_calibration_ones(stereo):
    K = vision.head_calibration()[1]
    assert np.allclose(stereo.K, K)
    assert abs(stereo.baseline - 0.1198) < 0.001
    assert stereo.P2[0, 3] == pytest.approx(-K[0, 0] * stereo.baseline)


def test_sheet_prints_the_tag_at_its_nominal_size(tmp_path):
    from PIL import Image
    path = vision.make_sheet(tmp_path / "sheet.png", dpi=300)
    img = np.array(Image.open(path).convert("L"))
    found = vision.detect(img)
    assert vision.SHEET_TAG_ID in found
    c = found[vision.SHEET_TAG_ID]
    side_px = np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)])
    assert side_px / 300 * 25.4 == pytest.approx(vision.SHEET_TAG_M * 1000, abs=0.5)


def test_bottom_of_the_view_on_the_table():
    """Documents why the tag goes beside the bottle: on a 0.78 m table the view starts ~0.38 m out."""
    T = vision.T_base_from_camera(LIFT)
    K = vision.head_calibration()[1]
    ray = T[:3, :3] @ np.linalg.inv(K) @ np.array([K[0, 2], vision.SIZE[1], 1.])
    t = (0.78 - T[2, 3]) / ray[2]
    assert 0.33 < T[0, 3] + t * ray[0] < 0.43
