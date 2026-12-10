"""Hand-eye check: hover the right hand above the tag-located cap and photograph it with the head camera.

Needs a running robot session (api mode). Light imports only (standard library + MaverClient), so it does not
disturb the session. Moves at 5 cm/s: up to a safe height, across to above the cap, takes one ZED frame, records the
hand's measured pose, then goes back the same way (across, down) and HOLDs. The photo + pose are analysed offline
(the session can be ended first) to see where the real fingers are relative to where the model says they are.

    .venv/bin/python scripts/handeye_hover.py runs/vision_<time>/bottle.json
"""
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from maver_mac.api import MaverClient  # noqa: E402

SAFE_Z = 0.98           # TCP height for travelling over the table (m)
HOVER_ABOVE_CAP = 0.15  # TCP this far above the cap centre (pads end up ~10-15 cm above it)
SPEED = 0.05


def main():
    v = json.loads(Path(sys.argv[1]).read_text())
    cap = v["cap_m"]
    out = PROJECT / "runs" / f"handeye_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    c = MaverClient()
    t0 = c.tcp()
    q = t0["right"]["quaternion_xyzw"]
    start = list(t0["right"]["position_m"])

    def go(p, label):
        print(f"right hand -> {label} {[round(x, 3) for x in p]}", flush=True)
        c.move_to(right=dict(position_m=p, quaternion_xyzw=q), speed_m_s=SPEED, timeout_s=60)

    try:
        go([start[0], start[1], SAFE_Z], "up")
        go([cap[0], cap[1], SAFE_Z], "across, above the cap")
        go([cap[0], cap[1], cap[2] + HOVER_ABOVE_CAP], "down to hover")
        time.sleep(1.5)
        state = c.state()
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-framerate", "15",
                        "-video_size", "3840x1080", "-pixel_format", "nv12", "-i", "ZED 2i", "-frames:v", "8",
                        "-update", "1", "-y", str(out / "zed.png")], timeout=30, check=False)
        (out / "pose.json").write_text(json.dumps(dict(bottle=v, tcp=state.get("tcp"), joints=state.get("joints"),
                                                       lift_m=state.get("lift_m")), indent=2))
        print(f"saved {out}/zed.png and pose.json", flush=True)
        go([cap[0], cap[1], SAFE_Z], "back up")
        go([start[0], start[1], SAFE_Z], "back across")
        go(start, "down to start")
    except KeyboardInterrupt:
        c.hold()
        raise
    finally:
        c.hold()
    print("done, HOLD")


if __name__ == "__main__":
    main()
