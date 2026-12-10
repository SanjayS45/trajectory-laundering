# Bottle-cap replay on the real Maver X4: night log, 9–10 December 2026

**Goal:** the head camera finds an ArUco tag, works out where the water bottle is in 3-D, and the robot replays the recorded
UMI grab-and-unscrew demo (UMI005, session 2) anchored on that bottle.

**Status at the end of the night**

| Part | State |
|---|---|
| Tag → bottle position (vision) | **Works on the real scene.** Cap found at e.g. (0.4616, −0.0621, 0.909) m, tag seen in 8/8 frames. |
| Reach check of the anchored demo | Works. Both arms reached 321/321 poses, and the start path 30/30. |
| Preloaded replay server + one-command run | Works. A run starts a few seconds after its job is queued. |
| Full anchored replay | **Not achieved yet.** One run moved the arms (00:49) but missed the bottle by about 10 cm. Every later try was stopped before motion (see the fault list). |

Nothing was bypassed: every refusal below came from the robot's own safety checks, and they all stayed in force.

---

## 1. What was built

| File | What it does |
|---|---|
| `src/maver_mac/vision.py` | ZED 2i through ffmpeg (3840×1080 side by side), factory calibration, stereo rectification, ArUco detection, stereo triangulation of the tag, transform from camera to base, bottle position from the tag, single-eye fallback (left or right). |
| `scripts/bottle_vision.py` | `sheet` (make the tag sheet), `see` (live check), `locate --cap-height H` → `runs/vision_*/bottle.json` + `overlay.jpg`. |
| `tests/test_vision.py` | 8 tests: synthetic stereo poses, CAD camera pose against the calibration, lift moves the camera straight up, sheet scale, field of view. |
| `scripts/replay_umi.py serve` | **Preloaded replay server.** It loads everything once (about 40 s), then each job file it sees runs this sequence: vision → anchor → reach check → start-path check → grippers → 5 s countdown → replay → park the grippers → reset the arms. A failure never kills the server. |
| `scripts/go.py` | Writes one job (`key=value` overrides, e.g. `hold_below=0.09 mono_side_mm=60.3`). |
| `scripts/run_now.py` | **One command for a run.** Makes sure the server is loaded, queues the job, starts the session, follows the log, and ends the session. Transient faults are retried automatically, up to 4 times. |
| `scripts/handeye_hover.py` | Hovers the right hand over the cap and grabs a camera frame (hand-eye check). Its first try failed: the hover height of 0.98 m with the rest orientation is out of reach. |
| `scripts/arm_pose.py` | Arm moves for resetting, e.g. `go --replay-start latest`. |
| `src/maver_mac/anchor.py` | Adds `pad_shift_g_m`: the pad offset in gripper axes, a calibration knob for the 10 cm miss. |
| `robot/configs/zed/SN32701991.conf` | ZED factory calibration, downloaded from `https://calib.stereolabs.com/?SN=32701991`. |

### The normal procedure (what to do next time)

Run everything from `robot/maver-mac`.

1. **Charge the robot to ≥ 20–30 %**, then **unplug the charger**. The robot refuses while charging.
2. Power the robot on. If the read-only monitor says "unexpected SDK control message", **power-cycle the robot**.
3. Put the iPad on the table and show the tag (DICT_4X4_50, id 0).
   - **Set Auto-Lock to Never**: Settings → Display & Brightness → Auto-Lock.
   - Stand the bottle on the circle beside the tag.
   - Turn the iPad so **the tag is farther from the robot than the bottle**. The camera only sees the table from about 0.38 m out, so a tag at the near edge gets cut off.
4. Bottle placement: the cap should be at **x ≈ 0.38–0.47 m** in front of the base, and **|y| ≤ 0.08 m**. At x = 0.54 m the left arm reaches only 149/321 poses, and the run is refused.
5. Run `.venv/bin/python scripts/run_now.py`. It loads the server if needed, then it's about 25 s to motion. Hold the E-stop.
6. The arms reset automatically after the run. If anything is left mid-way, use `scripts/arm_pose.py go --replay-start latest`, or let `reset_arms` in the server handle it.

Measured constants: the flange to pad centre is 13.5 cm, giving `pad_z = 0.005`. The table top to cap centre is 17.5 cm, giving `cap_height = 0.175`. The left hand grips 1 cm higher, so `hold_below = 0.09`. The iPad tag measures **60.3 mm**, so `mono_side_mm = 60.3`.

---

## 2. Timeline

| Time | What happened |
|---|---|
| Evening | Built and tested the vision module. CAD camera pose vs calibration: 3.3°. Tag sheet made. No printer, so the tag was shown on an iPad; its size is measured by stereo and corrected automatically. |
| 00:11–00:44 | Vision on the real scene. Cap at (0.516, 0.064, 0.913), then (0.542, −0.007, 0.911). Gripper USB dongle missing → replugged. 003R servo 1 was 8.9° past its limit → moved by hand. |
| **00:49** | **`replay_20261210_004858`: the only run that moved the arms.** The arms tracked their targets to within about 1 cm, but **the hands ended about 10 cm too far to one side (the user's left) of the bottle**. Stopped. |
| After 00:49 | A y − 0.10 m correction was drafted and **rejected** by the user ("don't hard-code; compute it from the tag"), and deleted. `pad_shift` was added as a proper calibration knob instead (not yet measured). |
| 01:00–01:45 | Preloaded server built. Repeated session failures: battery at 10–12 %, lift-brake fault, arm parking stops. A robot power cycle cleared the "unexpected SDK message" state. |
| 01:46–01:50 | Tag not seen: the iPad screen had gone to sleep, then the tag was cut off at the bottom of the view. |
| 01:51 | Vision + reach passed (cap 0.4616, −0.0621, 0.909). Refused on the start path because of a **server bug** (see section 4). Fixed. |
| 01:52–01:53 | Left arm parking stop; then **003L gripper: "no valid reply from servo 1"** → its USB was replugged; then a right arm "unexpected SDK command" fault. |
| 01:53 | Battery below 10 % → refused. |
| 02:00–02:10 | `run_now.py` with auto-retry. In turn, the attempts hit: arm parking stop, tag not seen (iPad asleep; tag cut off at the bottom edge), battery below 10 %, charger still connected, battery below 10 % again. Packed up. |

---

## 3. Faults seen and what to do

| Message | Meaning / cause | What worked |
|---|---|---|
| `battery below experimental 10% threshold or base warning` | The robot's own battery check. Below 10 % it refuses whole-body control. At exactly 10 % it flips between allowed and refused. | **Charge.** Don't run below about 15 %. Do not bypass it: low voltage under arm load can drop the arms. |
| `charging: disconnect charger before whole-body control` | The charger is still connected. | Unplug it, then start a new session. |
| `Fixed lift brake lost or measured lift moved` | Lift safety check; it happens even with the robot idle. It fired very often tonight. It also fired at 22:26–22:37 at higher battery, so **low battery is not proven to be the cause**. | End the session and start a new one. It is often fine on the next try. |
| `left/right parking/emergency stop is active: API communication timeout` | An arm controller timed out at session start. Very frequent tonight, usually on the first try. | End the session; run `scripts/clear_arm_stop.py -i en7 --side left/right` (it often reports "nothing to clear"); retry. `run_now.py` does this by itself. |
| `right downlink: unexpected SDK command, automatic rearm or clear-stop blocked` | The robot's safety layer saw a command it didn't send on the arm link. | End the session. If the read-only monitor then reports "read-only downlink blocked an unexpected SDK control message", **power-cycle the robot**. |
| Robot status unreadable (the monitor prints no battery line) | Same state as above. | Power-cycle the robot. Sessions can still start. |
| `tag DICT_4X4_50 id 0 not seen by both eyes in any of 8 frames` | (a) the iPad went to sleep (a black screen in the camera); (b) the tag's bottom edge was cut off by the bottom of the image; (c) detection flickers when the tag is small and near the edge — one eye sees it and the other doesn't. | (a) Set Auto-Lock to Never. (b) Turn the iPad so the tag is beyond the bottle. (c) The single-eye fallback now covers either eye (needs `mono_side_mm`), and the server looks up to 3 times and saves `no_tag_*.jpg` in the run folder. |
| `GripperError: 003L: no valid reply from servo 1 in 3 tries` | The gripper board's serial parser got stuck. | Replug that gripper's USB cable. Check the 12 V cable (it goes through the base E-stop). |
| Gripper USB missing | The grippers are on a second USB dongle that disconnected. | Replug it. Check with `ioreg -r -c IOUSBHostDevice -l`: the 003L serial ends in `0042…3658`, the 003R one in `0052…3658`. |
| `the start path is not reachable everywhere` / `right arm can't reach 321 of 321` with the bottle in a reachable place | **Server bug (fixed):** the reused arm model kept its inverse-kinematics seed from the previous job. | Fixed in `serve`: the seed is reset to rest for every job. |
| Server exited after a reach refusal | `check_anchor` calls `sys.exit` → `SystemExit` wasn't caught. | Fixed: the server catches `SystemExit` and keeps serving. |
| A run that stopped partway was reported as "done" | `serve` printed "job done" whatever the status. | Fixed: a run that didn't finish is reported as FAILED. |
| `target not reached … remaining error 0.270 m` (handeye_hover) | The hover pose (z 0.98 m with the rest orientation) is outside the arm workspace. | Use a lower hover, or a different orientation. |
| `arm_pose.py go --replay-start latest` went to the wrong place | "latest" was the anchored run, whose start is next to the bottle. | Reset with up → back → down moves; `reset_arms` in the server now does this. |
| Very slow ffmpeg captures | `replay_umi.py` sets macOS QoS to BACKGROUND at import, and the child ffmpeg inherits it. | `serve` raises QoS to USER_INITIATED before jobs. |
| `ffmpeg … timed out after 60 seconds` | Two processes opened the ZED at once. | Only one process should use the camera at a time; don't run `see`/test captures while the server is locating. |
| Port 8770 in use | macOS sharingd holds it. | Use `--port 8771`. |

---

## 4. The open problem: the 10 cm miss

- The only full run ended with both hands about 10 cm to one side (the user's left) of the bottle, though the arms tracked their targets to within about 1 cm. So the error is in **where the targets were computed**, not in the tracking.
- The CAD camera mount (`zed_landmark_candidate_20260930.json`, provisional) explains only about 2 cm, compared with the calibration.
- Remaining suspects:
  - the gripper pad / TCP model (which way the fingers point in the TCP frame);
  - the sign of y somewhere between the tag frame and base;
  - the circle offset along tag +x on the iPad: the sheet was designed for paper; on the iPad the circle is scaled by the measured tag size.
- **Narrowed down after the session (from the 00:49 logs, no robot):**
  - The hands went where they were told. The measured TCP during the grasp was (0.515, 0.07–0.08, 0.81) for the left hand, and (0.512, 0.058, 0.916) for the right. Vision's cap for that run was (0.520, 0.063, 0.927) (`runs/vision_20261210_004420/bottle.json`). So the arm, the IK and the replay are fine.
  - In `runs/vision_20261210_004420/overlay.jpg` the projected cap and table points land **on the real bottle**. So the tag detection, triangulation and circle offset are right in the camera's own frame.
  - That leaves the **camera → base transform** (`T_base_from_camera`: the provisional mount `zed_landmark_candidate_20260930.json` plus lift FK). An overlay can't reveal an error there, because it projects through the same camera. A camera yaw error of about 11° gives 10 cm sideways at 0.5 m. Also check the lift: that vision run took its lift value (0.422 m) from the last session log, not a live reading.
- **Next step: hand-eye calibration (measured, not hard-coded).** Tape a second tag (e.g. DICT_4X4_50 id 1) flat on one gripper. Move that arm to 6–10 known poses (`arm_pose.py`), and at each pose detect the tag with the head camera. Then solve for `T_mount_from_camera` (e.g. `cv2.calibrateHandEye`, or least squares on the tag positions against FK). Replace the provisional mount file with the result. This is the next thing to build.
- **Older idea, still valid as a check:** Hover one hand over the cap (a fixed `handeye_hover.py` with a reachable pose), photograph it with the head camera, and compare the hand's pixel position against the projected cap. Then set `pad_shift` (or fix the mount) from that measurement. The user's rule: no hard-coded bottle offsets; the position must come from the tag.

---

## 5. Tips

- **Load the replay before the session.** Its heavy imports would delay the session's control loop.
- End a session with `MaverClient().end_session()` (`/api/stop`). Check that `runs/current_session.json` disappears. If it's left over and no `maver-mac robot api` process is running, delete it.
- Arm motion only ever starts after the 5 s countdown. Have the E-stop in hand whenever `run_now.py` is running.
- Reset the arms after every run (the server does it; `arm_pose.py` otherwise).
- Look at the camera from the Mac with:
  `ffmpeg -f avfoundation -framerate 15 -video_size 3840x1080 -pixel_format nv12 -i "ZED 2i" -frames:v 10 -update 1 -y f.png`.
  View the **whole** 3840-wide frame; `sips` crops misled us once.
- Logs:
  - `runs/serve.log` (server);
  - `runs/replay_*/` (per run, with `bottle.json`, and `no_tag_*.jpg` when the tag wasn't seen);
  - `runs/session_*.log` (session output from `run_now.py`).
