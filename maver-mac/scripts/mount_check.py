#!/usr/bin/env python3
"""Check the mounting orientation of each UMI gripper.

The robot's two Arducam cameras are fixed to the grippers. This script turns ONE
wrist at a time by +-10 deg about each axis of deploy's TCP frame, holding the TCP position, and photographs the floor
with both cameras at each turn. How the picture moves tells which gripper axis each TCP axis is:

  turn about the camera's viewing axis          -> the picture spins in place
  turn about the camera's up/down axis (top)    -> the picture slides sideways
  turn about the camera's left/right axis       -> the picture slides up or down

Only the camera on the turning arm sees its picture move, which also tells which camera is on which arm.

Order (as replay_umi.py: heavy libraries load BEFORE the robot session):
  1. .venv/bin/python scripts/mount_check.py [--start-file PATH]   (loads, tests both cameras, then waits)
  2. start the robot session:  .venv/bin/maver-mac robot api -i YOUR_INTERFACE --execute --confirm-onsite-ready
  3. supervisor's go-ahead (type "ready", or create the --start-file)
Every move goes through MaverClient.move_to (speed-capped: 0.4 rad/s). Each arm returns to where it started.
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from maver_mac.api import MaverClient  # noqa: E402  (light)


def session_running():
    try:
        return MaverClient().state().get("phase") is not None
    except Exception:
        return False


if __name__ == "__main__" and session_running():
    sys.exit("A maver-mac robot session is running. Start this program BEFORE the session (it loads OpenCV).")

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

TURN_DEG = 10.0
SETTLE_S = 1.0
MIN_INLIERS = 20            # and at least MIN_SHARE of all matches: unrelated pictures give ~75 chance matches,
MIN_SHARE = 0.5             # but only ~0.2 of all matches; a real move or a still picture gives ~0.9 (2026-12-09)
RUNNING = ("running", "waiting_for_acceptance")


# ------------------------------------------------------------------ image motion (pure, tested)
def image_motion(before, after, max_features=1500):
    """(spin deg, dx px, dy px, matches) of `after` relative to `before` (grey uint8 images), from ORB matches and a
    similarity fit about the image centre. Spin is counter-clockwise positive as seen on screen; dx right, dy down.
    None if too few matches."""
    import cv2
    orb = cv2.ORB_create(max_features)
    k1, d1 = orb.detectAndCompute(before, None)
    k2, d2 = orb.detectAndCompute(after, None)
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < 20:
        return None
    a = np.float32([k1[m.queryIdx].pt for m in matches])
    b = np.float32([k2[m.trainIdx].pt for m in matches])
    c = np.float32([before.shape[1] / 2, before.shape[0] / 2])
    M, inliers = cv2.estimateAffinePartial2D(a - c, b - c, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or inliers is None or inliers.sum() < MIN_INLIERS or inliers.sum() < MIN_SHARE * len(matches):
        return None
    spin = -np.degrees(np.arctan2(M[1, 0], M[0, 0]))      # image y points down: flip to on-screen CCW
    return float(spin), float(M[0, 2]), float(M[1, 2]), int(inliers.sum())


def classify(motion, spin_min_deg=3.0, shift_min_px=25.0):
    """'spin', 'sideways', 'updown' or 'none' for one image_motion result."""
    if motion is None:
        return "none"
    spin, dx, dy, _ = motion
    shift = float(np.hypot(dx, dy))
    if abs(spin) >= spin_min_deg and 300 * np.radians(abs(spin)) > shift:   # spin moves a point 300 px out further
        return "spin"
    if shift < shift_min_px:
        return "none"
    return "sideways" if abs(dx) > abs(dy) else "updown"


# ------------------------------------------------------------------ hardware
def arducam_devices():
    """Find both gripper cameras by name because AVFoundation device indices can change."""
    import re
    import subprocess
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                             capture_output=True, text=True).stderr
    except FileNotFoundError:
        sys.exit("ffmpeg with AVFoundation support is required on PATH for the camera mount check.")
    _, marker, devices = out.partition("AVFoundation video devices:")
    if not marker:
        sys.exit(f"ffmpeg could not list AVFoundation cameras:\n{out.strip()}")
    video = devices.partition("AVFoundation audio devices:")[0]
    found = tuple(int(i) for i, name in re.findall(r"\] \[(\d+)\] (.+)", video) if name.startswith("Arducam"))
    if len(found) != 2:
        sys.exit(f"expected two Arducam cameras, found {found}: nothing opened")
    return found


class Cameras:
    """The two Arducams, named by order of first sight ('A', 'B'), told apart by their picture, never by device number
    alone: before and after every capture the device list is read again, and a capture is deleted unseen if the
    Arducam numbers changed meanwhile (it could then have come from the FaceTime camera)."""

    def __init__(self):
        self.devices = arducam_devices()
        self.last = None                       # slot -> the previous picture, to tell the two cameras apart
        self.swaps = 0

    def _capture(self, index, path):
        import subprocess
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "avfoundation", "-framerate", "30",
                        "-video_size", "1280x720", "-i", str(index), "-vf", "select=gte(n\\,30)", "-frames:v", "1",
                        "-update", "1", str(path)], check=True, timeout=30, stderr=subprocess.DEVNULL)

    def grab(self, out_dir, tag=""):
        import cv2
        frames = {}
        for slot, index in zip("AB", self.devices):
            path = out_dir / f"cam{slot}_{tag}.jpg"
            before = arducam_devices()
            self._capture(index, path)
            after = arducam_devices()
            if before != self.devices or after != self.devices:
                path.unlink(missing_ok=True)
                raise RuntimeError(f"camera numbers changed ({self.devices} -> {before} / {after}); picture deleted")
            frames[slot] = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if self.last is not None:
            # The two Arducams share a name and may swap device numbers between captures (seen 2026-12-09):
            # keep each picture with the camera whose previous picture it matches (one arm is always still).
            def n(a, b):
                m = image_motion(a, b)
                return 0 if m is None else m[3]
            same = n(self.last["A"], frames["A"]) + n(self.last["B"], frames["B"])
            crossed = n(self.last["A"], frames["B"]) + n(self.last["B"], frames["A"])
            if crossed > same:
                frames = {"A": frames["B"], "B": frames["A"]}
                for slot in "AB":
                    (out_dir / f"cam{slot}_{tag}.jpg").rename(out_dir / f"tmp{slot}.jpg")
                (out_dir / "tmpA.jpg").rename(out_dir / f"camB_{tag}.jpg")
                (out_dir / "tmpB.jpg").rename(out_dir / f"camA_{tag}.jpg")
                self.swaps += 1
        self.last = frames
        return frames


def turned(pose, axis, deg):
    """The same TCP position, orientation turned by `deg` about the TCP's own `axis` ('x', 'y' or 'z')."""
    q = (Rotation.from_quat(pose["quaternion_xyzw"]) * Rotation.from_euler(axis, deg, degrees=True)).as_quat()
    return dict(position_m=list(pose["position_m"]), quaternion_xyzw=q.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start-file", help="start when this file appears (it is removed), instead of typing ready")
    ap.add_argument("--sides", default="left,right")
    args = ap.parse_args()
    out = PROJECT / "runs" / f"mount_check_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    import cv2  # noqa: F401  (loaded now, before the session)
    caps = Cameras()
    caps.grab(out, "test")
    print(f"Both cameras work (pictures in {out}).\nNow start the robot session in another Terminal:\n"
          "  .venv/bin/maver-mac robot api -i YOUR_INTERFACE --execute --confirm-onsite-ready\nWaiting for it …", flush=True)
    while True:
        try:
            st = MaverClient().state()
            if st.get("fault"):
                sys.exit(f"session fault: {st['fault']}; nothing moved")
            if st.get("phase") in RUNNING and st.get("tcp"):
                break
        except Exception:
            pass
        time.sleep(1.)
    client = MaverClient()
    print("Robot session is running.\nEach wrist will turn by +-10 deg about three axes, one arm at a time, holding "
          "the hand's position, then return.\nKeep a hand on the E-stop; nobody within reach of the arms.", flush=True)
    if args.start_file:
        p = Path(args.start_file)
        print(f"Waiting for {p} …", flush=True)
        while not p.exists():
            time.sleep(.2)
        p.unlink()
    elif input('Type "ready" to start: ').strip().lower() != "ready":
        sys.exit("cancelled: nothing moved")
    results = {}
    try:
        for side in args.sides.split(","):
            home = client.state()["tcp"]
            start = {s: dict(home[s]) for s in ("left", "right")}
            base = caps.grab(out, f"{side}_home")
            results[side] = {}
            for axis in "xyz":
                for sign in (1, -1):
                    target = dict(start)
                    target[side] = turned(start[side], axis, sign * TURN_DEG)
                    client.move_to(left=target["left"], right=target["right"], wait=True, tolerance_m=.02,
                                   timeout_s=30)
                    time.sleep(SETTLE_S)
                    img = caps.grab(out, f"{side}_{axis}{'+' if sign > 0 else '-'}")
                    motion = {i: image_motion(base[i], img[i]) for i in base}
                    results[side][f"{axis}{'+' if sign > 0 else '-'}"] = {
                        i: dict(motion=m, kind=classify(m)) for i, m in motion.items()}
                    print(f"  {side} TCP {axis} {sign * TURN_DEG:+.0f} deg: " + "; ".join(
                        f"camera {i}: {classify(m)} {'' if m is None else '(spin %.1f deg, dx %.0f, dy %.0f px)' % m[:3]}"
                        for i, m in motion.items()), flush=True)
                    client.move_to(left=start["left"], right=start["right"], wait=True, tolerance_m=.02, timeout_s=30)
                    time.sleep(SETTLE_S)
    finally:
        try:
            client.hold()
        except Exception as e:
            print(f"hold: {e}", flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"results: {out / 'results.json'}\nThe arms are in HOLD; end the session in its own Terminal (Q).")


if __name__ == "__main__":
    main()
