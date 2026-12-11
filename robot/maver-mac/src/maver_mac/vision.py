"""Find the water bottle with the head ZED 2i and an ArUco tag, in the robot base frame.

Chain (every piece is measured, none is guessed):

1. Capture: the ZED 2i is a plain UVC camera on macOS (no Stereolabs SDK): one 3840x1080 frame = raw LEFT | RIGHT.
2. Rectify both halves with the camera's factory calibration (configs/zed/SN<serial>.conf, from Stereolabs'
   calibration server; OpenCV rational distortion k1..k6), onto the SAME rectified-left intrinsics the ZED SDK used
   for the head calibration (fx = 1055.28 at 1920x1080). Rectified rows agree to ~0.5 px (checked live 2026-12-09).
3. Detect the tag (cv2.aruco) in both rectified images and triangulate its four corners: a 3D tag pose that does not
   depend on the printed size (printers often scale). A single-camera PnP with the nominal size is kept as a check.
4. Rectified-left optical -> lift link: deploy's head calibration (calibration/config/camera/
   zed_landmark_candidate_20260930.json, T_mount_from_camera; a provisional fit, held-out error ~15 px ~ 1-2 cm).
   Lift link -> robot base: deploy's URDF (the lab config's maver_x4_gp80_zed_40deg.urdf) at the measured lift height.
5. Bottle from tag, "sheet" layout (bottle_sheet.pdf, landscape): the tag lies flat on the table, so the tag centre
   gives the table height, and the bottle stands on the printed circle BESIDE it, SHEET_BOTTLE_OFFSET_M along the
   tag's +x (right on the page). Beside, not in front or behind: the head camera looks 41 deg down, so its view of a
   0.78 m table starts only ~0.38 m in front of the robot (a tag on the robot side of a bottle at 0.40 m is out of
   view), and a 20 cm bottle hides ~15 cm of table behind it. Cap centre = circle centre raised by the measured
   table-to-cap-centre height.

Nothing here talks to the robot.
"""
import configparser
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import DEPLOY_ROOT, PROJECT_ROOT

ZED_SERIAL = "32701991"
ZED_CONF = PROJECT_ROOT.parent / "configs" / "zed" / f"SN{ZED_SERIAL}.conf"
HEAD_CAL = DEPLOY_ROOT / "calibration" / "config" / "camera" / "zed_landmark_candidate_20260930.json"
URDF = DEPLOY_ROOT / "robot_resources" / "urdf" / "maver_x4_gp80_zed_40deg.urdf"   # configs/hardware/lab_robot
LIFT_JOINT = "maver_x4_asm_URDF_joint_1"
LIFT_LINK = "maver_x4_asm_URDF_link_1"
SIZE = (1920, 1080)                       # one eye at FHD; the calibration's K is for this resolution

DICTIONARY = "DICT_4X4_50"                # printed tags; the lab's box tags are DICT_APRILTAG_36h11
SHEET_TAG_ID = 0
SHEET_TAG_M = 0.080                       # nominal printed tag side (black square), metres
SHEET_BOTTLE_OFFSET_M = 0.130             # circle centre from tag centre, along tag +x (right on the page)
SHEET_CIRCLE_D_M = 0.068                  # bottle footprint (500 mL bottle ~66 mm) drawn on the sheet


# ------------------------------------------------------------------ camera model
def load_zed_conf(path=ZED_CONF, res="FHD"):
    c = configparser.ConfigParser()
    if not c.read(path):
        raise FileNotFoundError(f"ZED factory calibration not found: {path}")

    def cam(side):
        s, d = c[f"{side}_CAM_{res}"], c[f"{side}_DISTO"]
        K = np.array([[float(s["fx"]), 0, float(s["cx"])], [0, float(s["fy"]), float(s["cy"])], [0, 0, 1.]])
        D = np.array([float(d[k]) for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")])
        return K, D
    st = c["STEREO"]
    rvec = np.array([float(st[f"RX_{res}"]), float(st[f"CV_{res}"]), float(st[f"RZ_{res}"])])
    # OpenCV stereo convention: x_right = R x_left + T; the right eye sits at +baseline, so T_x = -baseline.
    T = np.array([-float(st["Baseline"]), float(st["TY"]), float(st["TZ"])]) / 1000.
    return cam("LEFT"), cam("RIGHT"), rvec, T


def head_calibration(path=HEAD_CAL):
    d = json.loads(Path(path).read_text())
    return np.array(d["T_mount_from_camera"]), np.array(d["K"]), d.get("status", "")


class Stereo:
    """Rectifies raw ZED halves onto the SDK's rectified-left intrinsics and triangulates matched points."""

    def __init__(self, conf=ZED_CONF, K_rect=None):
        import cv2
        (Kl, Dl), (Kr, Dr), rvec, T = load_zed_conf(conf)
        R = cv2.Rodrigues(rvec)[0]
        R1, R2, P1, P2, *_ = cv2.stereoRectify(Kl, Dl, Kr, Dr, SIZE, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        K = np.array(K_rect if K_rect is not None else head_calibration()[1], float)
        self.K, self.baseline = K, float(np.linalg.norm(T))
        self.P1 = np.hstack([K, np.zeros((3, 1))])
        self.P2 = np.hstack([K, np.array([[-K[0, 0] * self.baseline], [0.], [0.]])])
        self.maps = (cv2.initUndistortRectifyMap(Kl, Dl, R1, self.P1, SIZE, cv2.CV_32FC1),
                     cv2.initUndistortRectifyMap(Kr, Dr, R2, self.P2, SIZE, cv2.CV_32FC1))

    def rectify(self, side_by_side):
        import cv2
        h, w = side_by_side.shape[:2]
        if (w, h) != (2 * SIZE[0], SIZE[1]):
            raise ValueError(f"expected a {2 * SIZE[0]}x{SIZE[1]} side-by-side frame, got {w}x{h}")
        halves = side_by_side[:, :SIZE[0]], side_by_side[:, SIZE[0]:]
        return tuple(cv2.remap(img, *m, cv2.INTER_LINEAR) for img, m in zip(halves, self.maps))

    def triangulate(self, pts_left, pts_right):
        """Matched rectified pixels (N,2) -> points (N,3) in the rectified-left optical frame (x right, y down,
        z forward), metres."""
        import cv2
        X = cv2.triangulatePoints(self.P1, self.P2, np.asarray(pts_left, float).T, np.asarray(pts_right, float).T)
        return (X[:3] / X[3]).T


# ------------------------------------------------------------------ robot model
def T_base_from_lift_link(lift_m, urdf=URDF):
    import pinocchio as pin
    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    q = pin.neutral(model)
    q[model.joints[model.getJointId(LIFT_JOINT)].idx_q] = lift_m
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    return data.oMf[model.getFrameId(LIFT_LINK)].homogeneous


def T_base_from_camera(lift_m):
    return T_base_from_lift_link(lift_m) @ head_calibration()[0]


# ------------------------------------------------------------------ tags
def detect(gray, dictionary=DICTIONARY):
    """{id: (4,2) corners}: OpenCV order top-left, top-right, bottom-right, bottom-left of the printed marker."""
    import cv2
    aruco = cv2.aruco
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    det = aruco.ArucoDetector(aruco.getPredefinedDictionary(getattr(aruco, dictionary)), params)
    corners, ids, _ = det.detectMarkers(gray)
    return {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def tag_frame(corners3d):
    """Pose of a square tag from its 4 corner points (TL, TR, BR, BL): marker frame x right, y up (on the print),
    z out of the print. Returns (R (3x3, columns = axes), centre (3,), mean side length, planarity residual)."""
    c = np.asarray(corners3d, float)
    centre = c.mean(axis=0)
    x = (c[1] - c[0]) + (c[2] - c[3])
    y = (c[0] - c[3]) + (c[1] - c[2])
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    side = float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))
    resid = float(np.abs((c - centre) @ z).max())
    return np.column_stack([x, y, z]), centre, side, resid


def pnp_centre(corners_px, K, side_m):
    """Single-camera tag centre (camera frame) from the nominal printed size: the check on the stereo result."""
    import cv2
    h = side_m / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
    ok, rvec, tvec = cv2.solvePnP(obj, np.asarray(corners_px, float), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        raise RuntimeError("PnP failed")
    return tvec.ravel()


# ------------------------------------------------------------------ capture
def ffmpeg_path():
    """Use the environment's AVFoundation build even without shell activation."""
    if path := shutil.which("ffmpeg"):
        return path
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def find_zed_index():
    """AVFoundation device index of the 'ZED 2i' (macOS)."""
    out = subprocess.run([ffmpeg_path(), "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True, timeout=20).stderr
    video = out.split("audio devices")[0]
    for line in video.splitlines():
        if "ZED" in line and "] [" in line:
            return int(line.rsplit("] [", 1)[1].split("]")[0])
    raise RuntimeError("ZED 2i not found among the Mac's cameras (is its USB plugged in?)")


def capture(n=8, skip=3):
    """n side-by-side 3840x1080 BGR frames from the ZED (the first `skip` are dropped: the camera's first frames are
    often partial)."""
    import cv2
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-framerate", "15",
               "-video_size", f"{2 * SIZE[0]}x{SIZE[1]}", "-pixel_format", "nv12", "-i", "ZED 2i:none", "-fps_mode", "passthrough",
               "-frames:v", str(n + skip), str(Path(tmp) / "f%03d.png")]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        files = sorted(Path(tmp).glob("f*.png"))[skip:]
        if not files:
            raise RuntimeError(f"no frames from the ZED: {r.stderr.strip()[-300:]}")
        return [cv2.imread(str(f)) for f in files]


# ------------------------------------------------------------------ the bottle
@dataclass
class TagObservation:
    tag_id: int
    frames: int                    # frames where both eyes saw it
    R_base_tag: np.ndarray         # tag axes in the base frame
    centre_base: np.ndarray
    side_stereo_m: float           # measured printed side (stereo, size-free)
    centre_pnp_base: np.ndarray    # single-camera check with the nominal side
    spread_m: float                # max distance of a frame's centre from the median
    planarity_m: float
    pixels_left: np.ndarray        # corners in the last rectified left image (for the overlay)


def pnp_pose(corners_px, K, side_m):
    """Single-camera tag pose (camera frame): (R, centre)."""
    import cv2
    h = side_m / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
    ok, rvec, tvec = cv2.solvePnP(obj, np.asarray(corners_px, float), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        raise RuntimeError("PnP failed")
    return cv2.Rodrigues(rvec)[0], tvec.ravel()


def observe_tag(frames, stereo, T_base_cam, tag_id=SHEET_TAG_ID, dictionary=DICTIONARY, nominal_side_m=SHEET_TAG_M,
                mono_side_m=None):
    """mono_side_m: when only the left eye sees the tag (the right one blocked), fall back to a single-camera pose
    with this KNOWN printed/displayed side (measured earlier with both eyes). Marked in the result."""
    import cv2
    centres, Rs, sides, pnps, flats, last_px = [], [], [], [], [], None
    mono = 0
    for f in frames:
        left, right = stereo.rectify(f)
        dl = detect(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), dictionary)
        dr = detect(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), dictionary)
        if tag_id in dl and tag_id not in dr and mono_side_m:
            R_cam, c_cam = pnp_pose(dl[tag_id], stereo.K, mono_side_m)
            Rs.append(T_base_cam[:3, :3] @ R_cam)
            centres.append(T_base_cam[:3, :3] @ c_cam + T_base_cam[:3, 3])
            pnps.append(centres[-1])
            sides.append(mono_side_m)
            flats.append(0.)
            last_px = dl[tag_id]
            mono += 1
            continue
        if tag_id in dr and tag_id not in dl and mono_side_m:
            # right eye alone: rectified right camera = left camera shifted +baseline along x, same axes
            R_cam, c_cam = pnp_pose(dr[tag_id], stereo.K, mono_side_m)
            c_cam = c_cam + np.array([stereo.baseline, 0., 0.])
            Rs.append(T_base_cam[:3, :3] @ R_cam)
            centres.append(T_base_cam[:3, :3] @ c_cam + T_base_cam[:3, 3])
            pnps.append(centres[-1])
            sides.append(mono_side_m)
            flats.append(0.)
            last_px = dr[tag_id]
            mono += 1
            continue
        if tag_id not in dl or tag_id not in dr:
            continue
        pl, pr = dl[tag_id], dr[tag_id]
        if np.abs(pl[:, 1] - pr[:, 1]).max() > 3.:          # rectified rows must agree: a mismatch, not this tag
            continue
        R_cam, c_cam, side, flat = tag_frame(stereo.triangulate(pl, pr))
        Rs.append(T_base_cam[:3, :3] @ R_cam)
        centres.append(T_base_cam[:3, :3] @ c_cam + T_base_cam[:3, 3])
        sides.append(side)
        flats.append(flat)
        p = pnp_centre(pl, stereo.K, nominal_side_m)
        pnps.append(T_base_cam[:3, :3] @ p + T_base_cam[:3, 3])
        last_px = pl
    if not centres:
        raise RuntimeError(f"tag {dictionary} id {tag_id} not seen by both eyes in any of {len(frames)} frames")
    C = np.array(centres)
    med = np.median(C, axis=0)
    # average rotation: mean of the axis vectors, re-orthonormalised
    u, _, vt = np.linalg.svd(np.mean(Rs, axis=0))
    R = u @ vt
    obs = TagObservation(tag_id, len(C), R, med, float(np.median(sides)), np.median(np.array(pnps), axis=0),
                         float(np.linalg.norm(C - med, axis=1).max()), float(np.max(flats)), last_px)
    obs.mono_frames = mono
    return obs


def bottle_from_sheet(obs, cap_height_m, offset_m=SHEET_BOTTLE_OFFSET_M):
    """Sheet layout: tag flat on the table; bottle on the circle `offset_m` along tag +x. Returns cap centre (base
    frame), table top z, tilt of the sheet from horizontal (deg)."""
    z_axis = obs.R_base_tag[:, 2]
    tilt = float(np.degrees(np.arccos(min(1., abs(z_axis[2])))))
    table_z = float(obs.centre_base[2])
    foot = obs.centre_base + offset_m * obs.R_base_tag[:, 0]
    cap = np.array([foot[0], foot[1], table_z + cap_height_m])
    return cap, table_z, tilt


# ------------------------------------------------------------------ printable sheet
def make_sheet(path, tag_id=SHEET_TAG_ID, dictionary=DICTIONARY, dpi=300):
    """US-letter landscape PDF (print at 100 %, no 'fit to page'): the tag, the bottle circle beside it, a 50 mm bar."""
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    mm = dpi / 25.4
    W, H = int(279.4 * mm), int(215.9 * mm)
    img = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=int(3.2 * mm))
    side = int(round(SHEET_TAG_M * 1000 * mm))
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)),
                                           tag_id, side)
    off = int(round(SHEET_BOTTLE_OFFSET_M * 1000 * mm))
    tx, ty = W // 2 - off // 2, int(H * 0.52)               # tag centre; the circle is `off` to its right
    img.paste(Image.fromarray(marker), (tx - side // 2, ty - side // 2))
    cx, cy = tx + off, ty                                  # circle centre: tag +x = right on the page
    r = int(round(SHEET_CIRCLE_D_M * 1000 * mm / 2))
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=0, width=6)
    draw.line([cx - 12, cy, cx + 12, cy], fill=0, width=3)
    draw.line([cx, cy - 12, cx, cy + 12], fill=0, width=3)
    bar_y = int(H * 0.92)
    draw.line([int(20 * mm), bar_y, int(70 * mm), bar_y], fill=0, width=6)
    draw.text((int(20 * mm), bar_y + 10), "50 mm   Check with a ruler after printing", fill=0, font=font)
    draw.text((int(20 * mm), int(10 * mm)), f"HexFellow    /    {dictionary} id {tag_id}, tag {SHEET_TAG_M * 1000:.0f} mm, "
              f"bottle centre {SHEET_BOTTLE_OFFSET_M * 1000:.0f} mm right of tag centre", fill=0, font=font)
    draw.text((int(20 * mm), int(16 * mm)), "Stand the empty bottle on the circle. Rotate the sheet so the tag is farther from the robot than the bottle.",
              fill=0, font=font)
    draw.text((int(20 * mm), int(H * 0.86)), "Print at 100% on US Letter. Keep the whole tag visible to both cameras.", fill=0, font=font)
    if str(path).lower().endswith(".pdf"):
        img.save(path, "PDF", resolution=dpi)
    else:
        img.save(path, dpi=(dpi, dpi))
    return path
