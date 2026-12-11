"""Find the water bottle with the head ZED 2i and an ArUco tag (see src/maver_mac/vision.py for the chain).

    # 1. Print the tag sheet at 100 % (no "fit to page"); check the 50 mm bar with a ruler
    .venv/bin/python scripts/bottle_vision.py sheet

    # 2. What does the head camera see? Lists every tag (both dictionaries) with its position in the robot base frame
    .venv/bin/python scripts/bottle_vision.py see

    # 3. Put the sheet flat on the table (tag farther from the robot than the bottle), stand the bottle on the circle, then:
    .venv/bin/python scripts/bottle_vision.py locate --cap-height 0.195
    #    --cap-height: table top to the middle of the cap (m), measured once for your bottle.
    #    Writes runs/vision_<time>/bottle.json (+ overlay.jpg) and prints the replay arguments. Then:
    .venv/bin/python scripts/replay_umi.py run <trajectory.npz> --vision runs/vision_<time>/bottle.json --pad-z ...

Uses the camera only: it never talks to the robot. It loads OpenCV and the robot model, so (like the replay) run it
while NO robot session is running. The lift height comes from --lift, else the last robot session's log (the lift
is locked during sessions, so it stays put between them); the replay refuses if the live lift differs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from maver_mac import vision  # noqa: E402
from maver_mac.api import MaverClient, MaverError  # noqa: E402

RUNS = PROJECT / "runs"


def last_logged_lift():
    """Lift height (m) measured at the end of the most recent robot session log, and that log's name."""
    for log in sorted(RUNS.glob("robot_api_*/control.jsonl"), reverse=True):
        lift = None
        with open(log) as f:
            for line in f:
                try:
                    m = json.loads(line).get("measured") or {}
                except ValueError:
                    continue
                v = (m.get("joint_positions") or {}).get(vision.LIFT_JOINT)
                if v is not None:
                    lift = v
        if lift is not None:
            return float(lift), log.parent.name
    return None, None


def lift_height(args):
    if args.lift is not None:
        return args.lift, "--lift"
    try:
        s = MaverClient().state()
        if s.get("lift_m") is not None:
            return float(s["lift_m"]), "live session"
    except MaverError:
        pass
    lift, src = last_logged_lift()
    if lift is None:
        sys.exit("lift height unknown: pass --lift (metres; the panel or `maver-mac monitor` shows it)")
    return lift, f"last session log {src}"


def cmd_sheet(args):
    out = Path(args.out or RUNS / "bottle_sheet.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    vision.make_sheet(out, tag_id=args.id)
    print(f"wrote {out}\nPrint at 100 % (Actual size). The tag's black square must measure "
          f"{vision.SHEET_TAG_M * 1000:.0f} mm and the bar 50 mm; the stereo measurement tolerates scaling, but the "
          "bottle circle's offset does not.")


def cmd_see(args):
    import cv2
    lift, src = lift_height(args)
    T = vision.T_base_from_camera(lift)
    stereo = vision.Stereo()
    frames = vision.capture(n=3)
    left, right = stereo.rectify(frames[-1])
    print(f"lift {lift:.3f} m ({src}); camera at {np.round(T[:3, 3], 3).tolist()} m in the base frame")
    for d in (vision.DICTIONARY, "DICT_APRILTAG_36h11"):
        dl = vision.detect(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), d)
        dr = vision.detect(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), d)
        for i in sorted(dl):
            if i not in dr:
                print(f"  {d} id {i}: left eye only")
                continue
            R, c, side, _ = vision.tag_frame(stereo.triangulate(dl[i], dr[i]))
            p = T[:3, :3] @ c + T[:3, 3]
            n = T[:3, :3] @ R[:, 2]
            print(f"  {d} id {i}: centre {np.round(p, 3).tolist()} m, side {side * 1000:.1f} mm, "
                  f"faces {np.round(n, 2).tolist()}, range {np.linalg.norm(c):.2f} m")
    out = Path(args.out or RUNS / f"vision_see_{time.strftime('%Y%m%d_%H%M%S')}.jpg")
    cv2.imwrite(str(out), cv2.resize(left, (960, 540)))
    print(f"rectified left image: {out}")


def cmd_locate(args):
    import cv2
    lift, src = lift_height(args)
    T = vision.T_base_from_camera(lift)
    stereo = vision.Stereo()
    frames = vision.capture(n=args.frames)
    mono = args.mono_side_mm / 1000 if args.mono_side_mm else None
    obs = vision.observe_tag(frames, stereo, T, tag_id=args.id, mono_side_m=mono)
    nominal = mono or vision.SHEET_TAG_M
    cap, table_z, tilt = vision.bottle_from_sheet(obs, args.cap_height)
    pnp_gap = float(np.linalg.norm(obs.centre_pnp_base - obs.centre_base))
    problems, notes = [], []
    if obs.frames < max(2, args.frames // 2):
        problems.append(f"tag seen in only {obs.frames}/{len(frames)} frames")
    if obs.spread_m > 0.005:
        problems.append(f"tag position jitters {obs.spread_m * 1000:.1f} mm between frames (> 5 mm)")
    if tilt > 12:
        problems.append(f"sheet tilted {tilt:.0f} deg from horizontal (> 12): is it flat on the table, tag up?")
    if obs.planarity_m > 0.004:
        problems.append(f"tag corners {obs.planarity_m * 1000:.1f} mm off a plane (> 4 mm): bad detection")
    scale = obs.side_stereo_m / vision.SHEET_TAG_M        # the whole sheet scales with the tag
    if abs(scale - 1) > 0.05:
        notes.append(f"printed tag measures {obs.side_stereo_m * 1000:.1f} mm, not {vision.SHEET_TAG_M * 1000:.0f}: "
                     "printer scaling; the bottle circle offset is scaled the same way and corrected for")
    offset = vision.SHEET_BOTTLE_OFFSET_M * scale            # the whole print scales together
    cap, table_z, tilt = vision.bottle_from_sheet(obs, args.cap_height, offset)
    if getattr(obs, "mono_frames", 0):
        notes.append(f"{obs.mono_frames}/{obs.frames} frames single-camera (right eye blocked), tag side "
                     f"{nominal * 1000:.1f} mm assumed")
    if pnp_gap > 0.03 and abs(scale - 1) <= 0.05:
        problems.append(f"stereo and single-camera tag positions differ by {pnp_gap * 1000:.0f} mm (> 30)")

    out = Path(args.out or RUNS / f"vision_{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    left, _ = stereo.rectify(frames[-1])
    if obs.pixels_left is not None:
        cv2.polylines(left, [obs.pixels_left.astype(int)], True, (0, 255, 0), 3)
    Ti = np.linalg.inv(T)
    for name, p, col in (("cap", cap, (0, 0, 255)), ("table", np.r_[cap[:2], table_z], (255, 0, 0))):
        pc = Ti[:3, :3] @ p + Ti[:3, 3]
        u = stereo.K @ pc
        u = (u[:2] / u[2]).astype(int)
        cv2.circle(left, tuple(int(v) for v in u), 12, col, 3)
        cv2.putText(left, name, (int(u[0]) + 15, int(u[1])), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
    cv2.imwrite(str(out / "overlay.jpg"), cv2.resize(left, (960, 540)))
    result = dict(
        cap_m=np.round(cap, 4).tolist(), table_z_m=round(table_z, 4), lift_m=round(lift, 4), lift_source=src,
        cap_height_m=args.cap_height, sheet_tilt_deg=round(tilt, 1),
        tag=dict(dictionary=vision.DICTIONARY, id=obs.tag_id, frames=obs.frames, of=len(frames),
                 centre_base_m=np.round(obs.centre_base, 4).tolist(),
                 y_axis_base=np.round(obs.R_base_tag[:, 1], 3).tolist(),
                 side_measured_mm=round(obs.side_stereo_m * 1000, 1), jitter_mm=round(obs.spread_m * 1000, 1),
                 pnp_vs_stereo_mm=round(pnp_gap * 1000, 1)),
        camera=dict(serial=vision.ZED_SERIAL, head_calibration=str(vision.HEAD_CAL.relative_to(vision.DEPLOY_ROOT)),
                    head_calibration_status=vision.head_calibration()[2],
                    T_base_from_camera=np.round(T, 5).tolist()),
        problems=problems, notes=notes, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "bottle.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"tag {vision.DICTIONARY} id {obs.tag_id}: seen {obs.frames}/{len(frames)} frames, jitter "
          f"{obs.spread_m * 1000:.1f} mm, measured side {obs.side_stereo_m * 1000:.1f} mm, "
          f"stereo vs single-camera {pnp_gap * 1000:.0f} mm")
    print(f"lift {lift:.3f} m ({src}); sheet tilt {tilt:.1f} deg")
    print(f"TABLE TOP z = {table_z:.3f} m;  CAP CENTRE = {np.round(cap, 3).tolist()} m  (robot base frame)")
    for n in notes:
        print("note:", n)
    for p in problems:
        print("PROBLEM:", p)
    print(f"saved {out / 'bottle.json'} and {out / 'overlay.jpg'}")
    if problems:
        sys.exit("not usable as is: fix the problems above and locate again")
    print(f"\nreplay with:  --vision {out / 'bottle.json'}   (equivalent to --cap {cap[0]:.3f} {cap[1]:.3f} "
          f"{cap[2]:.3f} --table-z {table_z:.3f})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--id", type=int, default=vision.SHEET_TAG_ID)
    s.add_argument("--out")
    for name in ("see", "locate"):
        q = sub.add_parser(name)
        q.add_argument("--lift", type=float, help="lift height (m); default: live session, else the last session log")
        q.add_argument("--out")
    loc = sub.choices["locate"]
    loc.add_argument("--cap-height", type=float, required=True, help="table top to the cap's centre (m)")
    loc.add_argument("--id", type=int, default=vision.SHEET_TAG_ID)
    loc.add_argument("--frames", type=int, default=8)
    loc.add_argument("--mono-side-mm", type=float,
                     help="if the right eye can't see the tag: its known side (mm, from an earlier stereo locate)")
    args = p.parse_args()
    {"sheet": cmd_sheet, "see": cmd_see, "locate": cmd_locate}[args.cmd](args)


if __name__ == "__main__":
    main()
