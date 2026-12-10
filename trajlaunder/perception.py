"""Head-camera perception: locate the water bottle from an ArUco marker on the table.

The same code runs on simulated and real images. Nothing here reads simulator
state: the inputs are an RGB image, the camera intrinsics K, and the encoder
joint positions (for the lift, which carries the head camera). The camera pose
comes from the robot model the same way the Hexfellow deploy stack computes it
(``hexfellow_deploy.robot.kinematics.Kinematics.camera_pose`` in simulation,
``hardware.observations.HardwareKinematics`` with the calibration json on the
robot).

Frames
------
* base: robot base frame, x forward, y left, z up.
* camera ("optical"): OpenCV convention, x right, y down, z forward (looking
  direction). This is the frame of ``T_base_cam`` everywhere in this module.
  MuJoCo cameras look along -z with y up; ``mujoco_cam_to_optical`` converts.
* marker: OpenCV ArUco convention, origin at the marker centre, x towards the
  marker image's right edge, y towards its top edge, z out of the printed face.
* bottle: origin at the bottle's footprint centre ON the table top (z = table
  top), z up along the bottle axis, x/y the bottle's own axes (yaw about z;
  the bottle is round, so yaw only says where the marker is). Same frame as
  ``trajlaunder.bottle.Bottle.frame``.

Physical marker placement (sim and hardware): the plate lies flat on the
table at ``marker_offset`` (x, y) in the bottle frame, with the marker image's
top edge pointing along bottle +y (i.e. marker x = bottle x, marker y = bottle
y, the way MuJoCo maps the texture onto the plate). See ``R_BOTTLE_MARKER``.

What the camera adds beyond the marker: the bottle's height (cap top) from
depth, because real bottles differ (``estimate_cap_height``), and a depth-
difference check that the bottle has not moved or tipped (``bottle_moved``).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .bottle import BODY_D, CAP_D, HEIGHT

PROJECT = Path(__file__).resolve().parents[1]


def _find_deploy() -> Path:
    """The deploy checkout matching the installed ``hexfellow_deploy`` package
    (see hexsim._find_deploy), else the first populated one."""
    import importlib.util
    spec = importlib.util.find_spec("hexfellow_deploy")
    if spec is not None and spec.origin:
        for parent in Path(spec.origin).resolve().parents:
            if (parent / "configs/controller/umi_pink_real.yaml").exists():
                return parent
    for cand in (PROJECT / "robot" / "hexfellow-deploy-106",
                 PROJECT / "external" / "hexfellow-deploy-106"):
        if (cand / "configs/controller/umi_pink_real.yaml").exists():
            return cand
    return PROJECT / "external" / "hexfellow-deploy-106"


HEX = _find_deploy()
URDF = HEX / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"
ASSEMBLY = HEX / "configs/robot/maver_gp80.yaml"
CALIBRATION = HEX / "robot_resources/config/camera/zed_landmark_candidate_20260930.json"
LIFT_JOINT = "maver_x4_asm_URDF_joint_1"

ARUCO_DICT = "DICT_4X4_50"
# Marker axes in the bottle frame, verified against the MuJoCo texture mapping
# (tests/test_perception.py::test_marker_corners_and_axes).
R_BOTTLE_MARKER = np.eye(3)
# Printed face height above the table top: MuJoCo plate centre is 0.5 mm up
# with a 0.5 mm half-thickness. A paper marker on hardware is ~0.1 mm: the
# 0.9 mm difference is far below the estimator's noise.
MARKER_FACE_Z = 0.001

# MuJoCo camera frame (x right, y up, looking along -z) -> OpenCV optical
# frame (x right, y down, looking along +z): flip y and z.
MJ_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])


# ----------------------------------------------------------------------
# Small SE(3) helpers
# ----------------------------------------------------------------------

def make_T(R=None, p=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rotvec_to_R(rv) -> np.ndarray:
    import cv2
    return cv2.Rodrigues(np.asarray(rv, float).reshape(3, 1))[0]


def rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def yaw_of(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------
# Camera frame conventions and camera pose
# ----------------------------------------------------------------------

def mujoco_cam_to_optical(R_world_mjcam: np.ndarray) -> np.ndarray:
    """Rotation of a MuJoCo camera (cam_xmat) -> rotation of its optical frame."""
    return np.asarray(R_world_mjcam, float).reshape(3, 3) @ MJ_TO_OPTICAL


def optical_to_mujoco_cam(R_world_optical: np.ndarray) -> np.ndarray:
    return np.asarray(R_world_optical, float) @ MJ_TO_OPTICAL  # involution


def mujoco_camera_pose(model, data, camera: str = "policy_rgb",
                       base_body: str | None = "mobile_base") -> np.ndarray:
    """Ground-truth optical-frame pose of a MuJoCo camera (sim only, for checks).

    With ``base_body`` the pose is expressed in that body's frame (the robot
    base, which can creep slightly on its planar joints in sim); with None it
    is in the MuJoCo world frame.
    """
    cid = model.camera(camera).id
    T = make_T(mujoco_cam_to_optical(data.cam_xmat[cid]), data.cam_xpos[cid])
    if base_body is not None:
        T = np.linalg.inv(body_pose(model, data, base_body)) @ T
    return T


def body_pose(model, data, name: str) -> np.ndarray:
    b = model.body(name).id
    return make_T(data.xmat[b].reshape(3, 3), data.xpos[b])


@lru_cache(maxsize=4)
def _kinematics(source: str, calibration_path: str | None):
    from hexfellow_deploy.robot.assembly import load_assembly
    assembly = load_assembly(ASSEMBLY)
    if source == "robot_optical_frame":
        from hexfellow_deploy.robot.kinematics import Kinematics
        return Kinematics(URDF, assembly)
    if source == "calibration":
        from hexfellow_deploy.hardware.config import load_camera_calibration
        from hexfellow_deploy.hardware.observations import HardwareKinematics
        cal = load_camera_calibration(calibration_path or CALIBRATION)
        return HardwareKinematics(URDF, assembly, {"primary": cal}, "primary")
    raise ValueError(f"unknown camera pose source {source!r}")


def camera_pose_in_base(joint_positions, source: str = "robot_optical_frame",
                        calibration_path: str | Path | None = None) -> np.ndarray:
    """Head (ZED left, rectified) optical-frame pose T_base_cam, 4x4.

    Computed by the deploy stack's own robot-only forward kinematics from the
    encoder joint positions, exactly as its camera components do:

    * ``source="robot_optical_frame"`` -- CAD optical frame
      (``zed_left_camera_frame_optical`` + the 25.15 mm lens offset). This is
      what the simulator uses to place the "policy_rgb" camera
      (scene YAML ``camera.pose_source: robot_optical_frame``).
    * ``source="calibration"`` -- FK to the calibration's ``mount_frame`` (the
      lift link) composed with ``T_mount_from_camera`` from the json. This is
      what ``NativeCamera``/``HardwareKinematics`` uses on the real robot.

    ``joint_positions`` is the encoder dict (``measured["joint_positions"]``)
    or just the lift joint value in metres; the camera rides on the lift, so
    no other joint affects it.
    """
    if np.isscalar(joint_positions):
        joint_positions = {LIFT_JOINT: float(joint_positions)}
    kin = _kinematics(source, str(calibration_path) if calibration_path else None)
    kin.update(dict(joint_positions))
    return np.array(kin.camera_pose().homogeneous, dtype=float)


def scale_intrinsics(K, from_wh, to_wh) -> np.ndarray:
    """Rescale K between resolutions (pixel-centre convention, as the deploy repo)."""
    K = np.array(K, float)
    sx, sy = to_wh[0] / from_wh[0], to_wh[1] / from_wh[1]
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K


def project(points_base, T_base_cam, K) -> np.ndarray:
    """Pinhole projection of Nx3 base-frame points -> Nx2 pixels (OpenCV)."""
    P = np.asarray(points_base, float).reshape(-1, 3)
    Tcb = np.linalg.inv(T_base_cam)
    Pc = P @ Tcb[:3, :3].T + Tcb[:3, 3]
    uv = Pc[:, :2] / Pc[:, 2:3]
    return uv @ np.asarray(K)[:2, :2].T + np.asarray(K)[:2, 2]


# ----------------------------------------------------------------------
# Marker detection
# ----------------------------------------------------------------------

@lru_cache(maxsize=2)
def _detector(dict_name: str = ARUCO_DICT):
    import cv2
    aruco = cv2.aruco
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3          # marker is ~25-35 px at ~1 m
    params.cornerRefinementMaxIterations = 50
    params.cornerRefinementMinAccuracy = 0.01
    params.minMarkerPerimeterRate = 0.02        # allow small markers at 640x360
    return aruco.ArucoDetector(aruco.getPredefinedDictionary(getattr(aruco, dict_name)), params)


def marker_object_points(marker_size: float) -> np.ndarray:
    """Corners in the marker frame, ArUco order TL, TR, BR, BL (IPPE_SQUARE)."""
    h = marker_size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


def find_marker_corners(rgb, marker_id: int = 7):
    """4x2 sub-pixel corners of ``marker_id`` (TL, TR, BR, BL) or None."""
    import cv2
    img = np.asarray(rgb)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = _detector().detectMarkers(gray)
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel()):
        if int(i) == marker_id:
            return c.reshape(4, 2).astype(np.float64)
    return None


def _pnp_solutions(corners, K, dist, marker_size):
    import cv2
    obj = marker_object_points(marker_size)
    dist = np.zeros(5) if dist is None else np.asarray(dist, float)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        obj, corners.reshape(4, 1, 2), np.asarray(K, float), dist,
        flags=cv2.SOLVEPNP_IPPE_SQUARE)
    sols = []
    for rv, tv, e in zip(rvecs, tvecs, np.asarray(errs).ravel()):
        sols.append((make_T(rotvec_to_R(rv), np.asarray(tv).ravel()), float(e)))
    return sols


def detect_marker(rgb, K, dist=None, marker_size: float = 0.06, marker_id: int = 7):
    """T_cam_marker (4x4, OpenCV optical camera frame) or None if not seen.

    cv2.aruco ArucoDetector with sub-pixel corner refinement, then
    solvePnP IPPE_SQUARE (lowest-reprojection-error solution).
    """
    corners = find_marker_corners(rgb, marker_id)
    if corners is None:
        return None
    sols = _pnp_solutions(corners, K, dist, marker_size)
    return min(sols, key=lambda s: s[1])[0]



# ----------------------------------------------------------------------
# Bottle pose
# ----------------------------------------------------------------------

def _ray_plane(uv, K, T_base_cam, z_plane):
    """Intersect pixel rays with the horizontal plane z = z_plane (base frame)."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    d_cam = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(K).T
    d = d_cam @ T_base_cam[:3, :3].T
    o = T_base_cam[:3, 3]
    s = (z_plane - o[2]) / d[:, 2]
    return o + s[:, None] * d, s


def _fit_planar_rigid(src_xy, dst_xy):
    """Least-squares 2D rotation + translation with dst = R src + t."""
    a, b = np.asarray(src_xy), np.asarray(dst_xy)
    ma, mb = a.mean(0), b.mean(0)
    H = (a - ma).T @ (b - mb)
    yaw = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = rot_z(yaw)[:2, :2]
    return yaw, mb - R @ ma


def estimate_bottle_pose(rgb, K, T_base_cam, *, marker_offset=(0.06, 0.09),
                         marker_size: float = 0.06, marker_id: int = 7,
                         table_z: float | None = None, dist=None,
                         method: str = "plane"):
    """Bottle pose in the base frame from one head-camera image.

    Returns ``(T_base_bottle, info)`` or ``(None, info)`` when the marker is
    not detected. ``T_base_bottle`` is 4x4 with origin at the bottle footprint
    centre on the table top (z = table top) and rotation a pure yaw about base
    z. ``marker_offset`` is where the marker centre sits in the bottle frame
    (``WorldParams.marker_offset`` in sim; measured with a ruler on hardware).

    method:
      * "plane" (default): the four refined corner rays are intersected with
        the table plane (z = ``table_z`` + marker thickness; if ``table_z`` is
        None, the plane height comes from the PnP estimate), then a planar
        rigid fit of the known marker square gives x, y, yaw. Uses the
        physical prior that the marker lies flat on the table, which removes
        the IPPE tilt ambiguity and most of the depth error of a ~30 px marker.
      * "pnp": full 6-DoF IPPE pose; of the two IPPE solutions the one whose
        normal is closest to base +z is used; yaw and xy are then read off.

    ``info`` holds: detected, corners_px, reproj_err_px (mean corner error of
    the reported pose re-projected), pnp_reproj_err_px, marker_side_px,
    range_m, tilt_deg (angle between PnP marker normal and base +z; large =>
    wrong extrinsics / marker not flat), ippe_ambiguity (error ratio of the
    two IPPE solutions, ~1 means ambiguous), plane_vs_pnp_mm (disagreement of
    the two methods), and a heuristic ``confidence`` in [0, 1].
    """
    K = np.asarray(K, float)
    T_base_cam = np.asarray(T_base_cam, float)
    info = dict(detected=False, method=method)
    corners = find_marker_corners(rgb, marker_id)
    if corners is None:
        info["confidence"] = 0.0
        return None, info
    if dist is not None and np.any(np.asarray(dist) != 0):
        import cv2
        und = cv2.undistortPoints(corners.reshape(-1, 1, 2), K, np.asarray(dist, float), P=K)
        corners_u = und.reshape(4, 2)
    else:
        corners_u = corners
    sols = _pnp_solutions(corners_u, K, None, marker_size)
    sols_b = [(T_base_cam @ T, e) for T, e in sols]
    # The marker lies flat: pick the IPPE solution whose normal points up.
    best = max(sols_b, key=lambda s: s[0][2, 2])
    T_base_marker_pnp, pnp_err = best
    errs = sorted(e for _, e in sols)
    ambiguity = float(errs[1] / max(errs[0], 1e-9)) if len(errs) > 1 else float("inf")

    obj = marker_object_points(marker_size)
    if table_z is None:
        z_face = float(T_base_marker_pnp[2, 3])
        table_z_used = z_face - MARKER_FACE_Z
    else:
        table_z_used = float(table_z)
        z_face = table_z_used + MARKER_FACE_Z

    if method == "plane":
        pts, s = _ray_plane(corners_u, K, T_base_cam, z_face)
        if np.any(s <= 0):
            info.update(detected=True, error="corner rays do not hit the table plane")
            info["confidence"] = 0.0
            return None, info
        yaw_m, t_m = _fit_planar_rigid(obj[:, :2], pts[:, :2])
    elif method == "pnp":
        Rm = T_base_marker_pnp[:3, :3]
        yaw_m = float(np.arctan2(Rm[1, 0] - Rm[0, 1], Rm[0, 0] + Rm[1, 1]))
        t_m = T_base_marker_pnp[:2, 3]
    else:
        raise ValueError(method)

    T_base_marker = make_T(rot_z(yaw_m), [t_m[0], t_m[1], z_face])
    T_bottle_marker = make_T(R_BOTTLE_MARKER, [marker_offset[0], marker_offset[1], MARKER_FACE_Z])
    T = T_base_marker @ np.linalg.inv(T_bottle_marker)
    yaw = yaw_of(T[:3, :3])
    T_base_bottle = make_T(rot_z(yaw), [T[0, 3], T[1, 3], table_z_used])

    # Quality.
    corners_hat = project((T_base_marker[:3, :3] @ obj.T).T + T_base_marker[:3, 3], T_base_cam, K)
    reproj = float(np.mean(np.linalg.norm(corners_hat - corners_u, axis=1)))
    side_px = float(np.mean(np.linalg.norm(corners_u - np.roll(corners_u, 1, 0), axis=1)))
    tilt = float(np.degrees(np.arccos(np.clip(T_base_marker_pnp[2, 2], -1, 1))))
    plane_vs_pnp = float(np.linalg.norm(T_base_marker_pnp[:2, 3] - T_base_marker[:2, 3]) * 1000)
    rng = float(np.linalg.norm(T_base_marker[:3, 3] - T_base_cam[:3, 3]))
    # Heuristic confidence: penalise small markers, high reprojection error,
    # and a PnP normal far from vertical (bad extrinsics / not flat).
    conf = (np.clip((side_px - 10) / 20, 0, 1) * np.exp(-reproj / 1.5)
            * np.exp(-max(tilt - 5, 0) / 10))
    info.update(detected=True, corners_px=corners.tolist(), reproj_err_px=reproj,
                pnp_reproj_err_px=float(pnp_err), marker_side_px=side_px, range_m=rng,
                tilt_deg=tilt, ippe_ambiguity=ambiguity, plane_vs_pnp_mm=plane_vs_pnp,
                table_z_used=table_z_used, T_base_marker=T_base_marker.tolist(),
                confidence=float(conf))
    return T_base_bottle, info


# ----------------------------------------------------------------------
# Bottle geometry in the image, height and motion from depth
# ----------------------------------------------------------------------

def bottle_outline_points(T_base_bottle, diameter: float = BODY_D, height: float = HEIGHT,
                          margin: float = 0.0, n: int = 24) -> np.ndarray:
    """Points on the bottom and top rims of the bottle's bounding cylinder."""
    r = diameter / 2 + margin
    H = height + margin
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([r * np.cos(a), r * np.sin(a)])
    pts = np.vstack([np.column_stack([ring, np.full(n, z)]) for z in (0.0, H)])
    T = np.asarray(T_base_bottle)
    return pts @ T[:3, :3].T + T[:3, 3]


def bottle_roi_mask(T_base_bottle, T_base_cam, K, size_wh, *, diameter: float = BODY_D,
                    height: float = HEIGHT, margin: float = 0.01) -> np.ndarray:
    """Boolean image mask of the bottle's (inflated) cylinder silhouette."""
    import cv2
    uv = project(bottle_outline_points(T_base_bottle, diameter, height, margin), T_base_cam, K)
    hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
    mask = np.zeros((size_wh[1], size_wh[0]), np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


def bottle_moved(depth_before, depth_after, roi=None, *, change_m: float = 0.004,
                 frac_threshold: float = 0.05, ignore=None):
    """Flag bottle motion (slid, tipped, knocked over) by differencing depth.

    Pixels in the bottle ROI whose depth changed by more than ``change_m``
    (both readings valid) are counted; the bottle is flagged as moved when
    their fraction of valid ROI pixels exceeds ``frac_threshold``. ``ignore``
    is an optional mask (e.g. the arm silhouette from
    ``HexSim.render_head_depth_masked``) excluded from the comparison: a hand
    on the cap must not count as the bottle moving. The cap turning does not
    trip it either: its 3 mm/turn rise is under ``change_m``.

    Returns dict(moved, changed_frac, changed_px, valid_px, max_change_m,
    median_change_m, changed_mask).
    """
    a = np.asarray(depth_before, np.float32)
    b = np.asarray(depth_after, np.float32)
    valid = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
    if roi is not None:
        valid &= np.asarray(roi, bool)
    if ignore is not None:
        valid &= ~np.asarray(ignore, bool)
    diff = np.abs(b - a)
    changed = valid & (diff > change_m)
    nv = int(valid.sum())
    frac = float(changed.sum() / nv) if nv else 0.0
    return dict(moved=bool(frac > frac_threshold), changed_frac=frac,
                changed_px=int(changed.sum()), valid_px=nv,
                max_change_m=float(diff[valid].max()) if nv else 0.0,
                median_change_m=float(np.median(diff[changed])) if changed.any() else 0.0,
                changed_mask=changed)


def _depth_points_in_frame(depth, K, T_base_cam, T_base_frame, robot_mask=None):
    """Back-project valid depth pixels into an object frame (Nx3)."""
    d = np.asarray(depth, np.float64)
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    ok = (d > 0.05) & np.isfinite(d)
    if robot_mask is not None:
        ok &= ~np.asarray(robot_mask, bool)
    Kinv = np.linalg.inv(np.asarray(K, float))
    pix = np.stack([u[ok], v[ok], np.ones(ok.sum())], 0)
    Pc = (Kinv @ pix) * d[ok]
    Pb = (T_base_cam[:3, :3] @ Pc).T + T_base_cam[:3, 3]
    Ti = np.linalg.inv(T_base_frame)
    return Pb @ Ti[:3, :3].T + Ti[:3, 3]


def estimate_cap_height(depth, K, T_base_cam, T_base_bottle, *, robot_mask=None,
                        radius: float = CAP_D / 2 - 0.006, nominal: float = HEIGHT,
                        min_px: int = 10):
    """Height of the cap's top face above the table, from a depth image.

    Back-projects depth pixels into the (marker-based) bottle frame, keeps
    points within ``radius`` of the bottle axis and above 70% of the nominal
    height (that excludes the table and the bottle's shoulder, and the 6 mm
    inset from the cap edge tolerates a few mm of marker xy error), and
    returns the median height of the uppermost cluster with the number of
    supporting pixels, or ``(None, n)`` with fewer than ``min_px``.

    Why: real bottles of "the same" size differ by several mm in height, and
    a top-down cap grasp planned at the nominal height would close the pads
    on air or press the gripper into the cap. The nominal is
    ``bottle.HEIGHT``; in sim the cap top sits at CAP_CENTRE_Z + CAP_H/2.
    """
    Pt = _depth_points_in_frame(depth, K, T_base_cam, T_base_bottle, robot_mask)
    r = np.hypot(Pt[:, 0], Pt[:, 1])
    sel = (r < radius) & (Pt[:, 2] > 0.7 * nominal) & (Pt[:, 2] < 1.5 * nominal)
    z = Pt[sel, 2]
    if z.size < min_px:
        return None, int(z.size)
    top = z[z > np.percentile(z, 75) - 0.003]          # the top face, not the cap's side
    return float(np.median(top)), int(top.size)


def draw_detection(rgb, info, T_base_bottle, T_base_cam, K, height: float = HEIGHT):
    """RGB overlay: refined marker corners, marker axes, estimated bottle cylinder."""
    import cv2
    img = np.ascontiguousarray(np.asarray(rgb).copy())
    if info.get("corners_px") is not None:
        c = np.asarray(info["corners_px"])
        cv2.polylines(img, [c.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 1, cv2.LINE_AA)
        for k, p in enumerate(c):
            cv2.circle(img, tuple(int(round(v)) for v in p), 2, [(255, 0, 0), (0, 255, 0),
                       (0, 0, 255), (255, 255, 0)][k], -1, cv2.LINE_AA)
    if T_base_bottle is not None:
        Tm = np.asarray(info["T_base_marker"])
        ax = np.array([[0, 0, 0], [0.04, 0, 0], [0, 0.04, 0], [0, 0, 0.04]])
        uv = project(ax @ Tm[:3, :3].T + Tm[:3, 3], T_base_cam, K)
        for k, col in zip(range(1, 4), [(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
            cv2.line(img, tuple(np.int32(uv[0])), tuple(np.int32(uv[k])), col, 1, cv2.LINE_AA)
        n = 24
        pts = project(bottle_outline_points(T_base_bottle, height=height, n=n), T_base_cam, K)
        for ring in (pts[:n], pts[n:]):
            cv2.polylines(img, [ring.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 1,
                          cv2.LINE_AA)
        for k in (0, n // 4, n // 2, 3 * n // 4):
            cv2.line(img, tuple(np.int32(pts[k])), tuple(np.int32(pts[n + k])), (0, 255, 255), 1,
                     cv2.LINE_AA)
    return img


def load_intrinsics_from_calibration(path=CALIBRATION, calib_wh=(1920, 1080),
                                     image_wh=(640, 360)) -> np.ndarray:
    """K for the policy image, from the calibration json (hardware path)."""
    K = np.asarray(json.loads(Path(path).read_text())["K"], float)
    return scale_intrinsics(K, calib_wh, image_wh)
