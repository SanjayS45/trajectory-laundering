"""Estimate a tabletop tag's metric pose in the robot base from one calibrated image."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def rigid(value):
    t = np.asarray(value, dtype=float)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("Expected a rigid 4x4 transform in metres")
    return t


def dictionary(name):
    if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise ValueError("Unknown ArUco dictionary " + name)
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def register(image, config):
    height, width = image.shape[:2]
    if list(config["image_size_px"]) != [width, height]:
        raise ValueError("Camera calibration resolution and frame size differ")
    k = np.asarray(config["K"], dtype=float)
    dist = np.asarray(config["distortion"], dtype=float)
    edge = float(config["black_square_m"])
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or not np.isfinite(edge)
        or not np.isfinite(dist).all()
        or min(k[0, 0], k[1, 1], edge) <= 0
    ):
        raise ValueError("Invalid intrinsics or measured black-square width")
    opt = cv2.aruco.DetectorParameters()
    opt.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(
        dictionary(config["dictionary"]), opt
    ).detectMarkers(image)
    hits = [] if ids is None else np.flatnonzero(ids.ravel() == config["id"])
    if len(hits) != 1:
        raise ValueError(f"Expected one tag with ID {config['id']}, found {len(hits)}")
    pixels = corners[int(hits[0])].reshape(4, 2).astype(np.float64)
    obj = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * edge / 2
    _, rotations, positions, _ = cv2.solvePnPGeneric(
        obj, pixels, k, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if "T_base_camera_optical" in config:
        base_cam = rigid(config["T_base_camera_optical"])
    else:
        base_cam = rigid(config["T_base_mount"]) @ rigid(config["T_mount_from_camera"])
    candidates = []
    for rv, tv in zip(rotations, positions):
        R = cv2.Rodrigues(rv)[0]
        xyz = obj @ R.T + tv.ravel()
        if min(xyz[:, 2]) <= 0 or R[:, 2] @ tv.ravel() >= 0:
            continue
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, tv.ravel()
        base_tag = base_cam @ T
        if base_tag[2, 2] < np.cos(np.deg2rad(config.get("max_table_tilt_deg", 15))):
            continue
        projected = cv2.projectPoints(obj, rv, tv, k, dist)[0].reshape(4, 2)
        rms = float(np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=1))))
        candidates.append((rms, base_tag, tv.ravel()[2]))
    candidates.sort(key=lambda item: item[0])
    if not candidates or candidates[0][0] > config.get("max_reprojection_px", 1.5):
        raise ValueError(
            "No consistent upward-facing table pose within reprojection tolerance"
        )
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.15:
        relative = candidates[0][1][:3, :3].T @ candidates[1][1][:3, :3]
        if np.trace(relative) < 1 + 2 * np.cos(np.deg2rad(3)):
            raise ValueError(
                "Ambiguous planar tag pose; take an oblique view or use a board"
            )
    rms, T, depth = candidates[0]
    return dict(
        T_base_tag=T.tolist(),
        camera_depth_m=float(depth),
        reprojection_rms_px=rms,
        id=int(config["id"]),
        dictionary=config["dictionary"],
        black_square_m=edge,
        corners_px=pixels.tolist(),
    )


def capture_zed(serial, config):
    """Capture one timestamped left-rectified frame without opening any robot actuator."""
    import pyzed.sl as sl

    camera = sl.Camera()
    init = sl.InitParameters(
        camera_resolution=sl.RESOLUTION.HD1080,
        camera_fps=30,
        depth_mode=sl.DEPTH_MODE.NONE,
    )
    init.set_from_serial_number(serial)
    rc = camera.open(init)
    if rc != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"ZED open failed: {rc}")
    try:
        deadline = time.monotonic() + 8
        while camera.grab() != sl.ERROR_CODE.SUCCESS:
            if time.monotonic() >= deadline:
                raise RuntimeError("ZED returned no frame within eight seconds")
        stamp = camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        mat = sl.Mat()
        if camera.retrieve_image(mat, sl.VIEW.LEFT) != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError("ZED left image could not be retrieved")
        frame = cv2.cvtColor(mat.get_data(), cv2.COLOR_BGRA2BGR)
        lens = camera.get_camera_information().camera_configuration.calibration_parameters.left_cam
        cfg = dict(
            config,
            K=[[lens.fx, 0, lens.cx], [0, lens.fy, lens.cy], [0, 0, 1]],
            distortion=[0] * 5,
            image_size_px=[frame.shape[1], frame.shape[0]],
        )
        return (
            frame,
            cfg,
            dict(
                serial=serial,
                image_timestamp_ns=int(stamp),
                optical_frame="zed_left_camera_frame_optical",
                view="left rectified",
            ),
        )
    finally:
        camera.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path)
    group.add_argument(
        "--zed-serial",
        type=int,
        help="Capture the left rectified head image and intrinsics using Zi's ZED SDK",
    )
    group.add_argument(
        "--camera", type=int, help="OpenCV capture index of the calibrated camera"
    )
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    config = json.loads(a.calibration.read_text())
    metadata = {}
    if a.zed_serial is not None:
        frame, config, metadata = capture_zed(a.zed_serial, config)
    elif a.image:
        frame = cv2.imread(str(a.image))
    else:
        cap = cv2.VideoCapture(a.camera)
        try:
            w, h = config["image_size_px"]
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera returned no frame")
        finally:
            cap.release()
    if frame is None:
        raise ValueError("No camera image")
    result = register(frame, config)
    result.update(metadata)
    result["source"] = (
        "simulated_head_camera"
        if config.get("source") == "simulation"
        else "external_camera_frame"
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.zed_serial is not None:
        cv2.imwrite(str(a.out.with_suffix(".png")), frame)
        a.out.with_suffix(".camera.json").write_text(
            json.dumps(config, indent=2) + "\n"
        )
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Tag {result['id']}, camera depth {result['camera_depth_m']:.3f} m, RMS {result['reprojection_rms_px']:.2f} px"
    )


if __name__ == "__main__":
    main()
