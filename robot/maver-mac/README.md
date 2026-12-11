# maver-mac — control a Maver X4 from macOS over Ethernet

`hexfellow-deploy-106` is the lab's control software for the customised Maver X4
(swerve base, Theta lift, two Archer X7 arms). It only runs on Ubuntu.
**maver-mac** runs that same software on macOS (Apple Silicon), with extra tools:

## Local Mac setup for UMI005 session 2

**Full physical replay is blocked for the Dec 10 recording.** The team filter withheld
473 left-hand positions in three intervals. The longest interior loss runs from 25.00 to
26.69 s. The old prepared file interpolated through it. The new preparation retains two
independent previews and leaves the old file untouched. Neither preview authorizes motion.

### Reproduce the offline check

From `robot/maver-mac` in a full checkout, install the replay extras using the existing
setup script. Keep the robot session closed during preparation, IK tests, rendering and
simulation. Replace the output directory below with an unused one on each run.

```bash
.venv/bin/python scripts/replay_umi.py prepare runs/recordings/UMI005_20261121T223458Z --out runs/replay_filtered
```

This command exits nonzero when the full recording fails. Read `decision.json`,
`segments.csv`, and the per-preview `report.json`. The filter checks both hands on the
same clock and uses the accepted or repaired XYZ values from the team's timeline. It
checks orientations and encoder freshness before resampling. A gap in either hand splits
both hands. No smoothing crosses the boundary. The original timestamps and head reference
are preserved. The first preview covers the measured contact windows at 4–22 s (left)
and 7–15 s (right). The second lacks that reference and cannot be anchored on its own.

The commands below use **historical files from this Mac**. The check writes its report
and exits 2 if a source, reach, geometry, speed or finger check blocks the run. The
simulation independently allows offline inspection of a blocked preview.

```bash
preview=runs/replay_filtered/preview_01/trajectory.npz
control=runs/robot_api_20261210_134023/control.jsonl
bottle=runs/replay_20261210_134030/bottle.json
.venv/bin/python scripts/check_recording.py "$preview" --control "$control" --bottle "$bottle" --baseline --out runs/replay_filtered/preview_01-ik.json
.venv/bin/python scripts/replay_offline.py --trajectory "$preview" --control "$control" --bottle "$bottle"
```

The diagnostic uses the archived job's 90 mm hold offset, 5 mm pad offset and zero pad shift.
The original 422 mm lift and rest angles produced 353 left-arm misses in 441 preview
checks. With the measured 300 mm lift and 14 measured arm angles both arms passed
2,197 targets each at the arm command rate. The minimum modeled pad-center clearance
was 46 mm. Those samples do not test the approach, collisions or real contact.
The right gripper shear would be limited on 17.59% of samples and the right finger
speed exceeds 30°/s on 7.68%. Revisit the encoder mapping and timing before replay.

MuJoCo starts at the first solved pose in free air. The GP80 jaws use binary commands
from recorded holds. The simulation saves the continuous UMI signals separately.
For a video, pass the simulator output directory and an MP4 destination to
`scripts/render_offline.py`. No arguments to `replay_offline.py` selects the original,
unaudited baseline for comparison only.

### UMI contact rehearsal and quick lab recheck

Watch the [33-second rehearsal video](docs/umi005-rehearsal/UMI005-lab-rehearsal.mp4).
At 0:08 in the video, watch the left gripper on the CAD side. Its finger housing
contacts the bottle before the pads surround it. The bottle tips in simulation.
Compare the [CAD result](docs/umi005-rehearsal/CAD-report.json) with the
[nominal result](docs/umi005-rehearsal/Nominal-report.json). The
[source filter report](docs/umi005-rehearsal/Source-filter.json) gives the three
withheld intervals and the two retained previews. Watching this saved run
requires only a video player. Regenerating it requires the recording, CAD,
and archived setup files described below.

For the Dec 10 lab rehearsal, the optional CAD inputs are Hunter’s two
actuated MuJoCo XML files and their sibling `meshes` directory. The full checkout
must contain the team's `bottle-replay/work/umi-demo` and wrist-run assets.
Use the existing Mac virtual environment with no controller session active.

```bash
export HUNTER_DIR="/path/to/Hunters/mujoco"
.venv/bin/python scripts/recheck_lab.py
.venv/bin/python scripts/recheck_lab.py --simulate
```

The first command repeats the archived IK and finger checks. The second also
runs both contact simulations and renders the comparison. For another archived
setup supply matching `--control` and `--bottle` paths. Each invocation makes a
new `runs/recheck_*` folder. Both use the first audited preview, which retains
the reference intervals of session 2. The comparison continues after IK misses
for diagnosis. A finished check never authorizes or sends robot motion.

Once the operator has resolved the previous shutdown fault, the optional
`--capture` mode runs the Mac preflight, reads monitor telemetry and captures
a new stereo observation. Supply `--table-z`, `--cap-height` and `--edge-m` in
metres. The cap height is measured from the tabletop to the cap center.
The edge is the near edge along base X. Use `-i` for a specific wired interface.
Inspect `vision/overlay.jpg` and compare base-frame coordinates with an independent
measurement. Add `--simulate` to repeat the contact comparison for that placement.

Each run uses the same recorded motions and both of Hunter's actuated grippers.
The nominal mapping assumes a pad 5 mm in front of the deployment TCP. The CAD
mapping uses the mirrored fixed sites and the simulated mechanisms move with
shear. Their actual pad motion can differ from either fixed reference. The two
simulations include the sampled joint state, lift, up/across/down approach, driver
clamp and rate planner, table, spacer, free bottle and a passive cap thread. The
reported contact events use penetrating geom pairs. Positive-margin pad forces
can exist before penetration. This is a simulated position controller with gravity
compensation, not a test of the physical driver or a complete collision certificate.

The saved placement includes 8/8 tag detections and measured table and cap heights.
The separate synthetic stereo projection only tests the detector and triangulation
on ideal rectified images. It cannot validate the real camera-to-base calibration.
The archive lacks sheet yaw and table depth, so the simulation defaults to −90°
and 0.30 m. The bottle shape, 10 mm spacer height, 48 mm spacer radius and
one-turn thread with 3 mm lead are approximations. On the archived run the CAD
right arm missed four approach targets. The left finger base caught the bottle
around recording 3.596 s. Neither mapping demonstrated cap removal.

### At the lab

Have the operator investigate the previous controller/shutdown fault before any
further robot session. Recheck camera-to-base alignment against a measured target
and confirm the real table, grippers, and bottle geometry. The saved tag observation
and historical joint state cannot establish the present setup. Never run a renderer
or a second heavy Python process during a live control session.

`scripts/lab_check.py` checks the wired link, controllers, ZED and power without
requesting motion. The anchored path uses the current lift and both arms on each job.
It refuses stale or incomplete measurements, a lift mismatch over 5 mm or a change of
more than 0.01 rad in any arm joint after the reach check. It uses the requested pad
shift for IK and keeps the 30 mm table guard. Real gripper commands outside the driver's
range or speed limits are refused. Recalibrate contact intervals for another recording.

The local launcher requires an explicit interface, on-site and empty-jaw
confirmations, a fresh reading of at least 20% charge with the robot unplugged,
and one operator confirmation. It does not auto-clear stops or retry motion.

| What you can do | Command |
|---|---|
| Practise safely in the simulator | `maver-mac sim drag` / `maver-mac sim api` |
| Check the Mac, cable and robot before a session | `maver-mac preflight -i en5` |
| Watch the real robot live, **with no way to move it** | `maver-mac monitor -i en5` |
| Drag the robot's hands with the mouse (like deploy) | `maver-mac robot drag -i en5 --execute --confirm-onsite-ready` |
| Drive the base, set the lift height, run Python scripts | `maver-mac robot api -i en5 --execute --confirm-onsite-ready [--lift 0.30]` |

## Install on an Apple Silicon Mac

Clone or download the full GitHub repository into a directory of your choice.
Keep `maver-mac/`, `hexfellow-deploy-106/`, and `umi_gripper_driver/` side by side.
The deployment directory contains the runtime, robot configuration, and model resources.
The UMI driver is used by the replay and gripper tools.

Install `uv` and the Xcode Command Line Tools (`xcode-select --install`).
Use a native Apple Silicon terminal. The setup script creates a Python 3.10
environment in `.venv/`, installs the simulation and replay dependencies, and
builds the deployment's collision kernel. The robot SDK is pinned to
`hex-device==1.4.10`.

From the repository root, run:

```bash
cd maver-mac
bash setup-macos.sh
.venv/bin/python -m pytest -q
.venv/bin/maver-mac sim api
```

Run the examples below from `maver-mac/`. You can activate the environment with
`source .venv/bin/activate` to use `maver-mac` and `python` directly.
If you move an installed checkout, recreate its virtual environment with the setup
script. Git excludes `.venv/`, `runs/`, and other generated files.

The real-robot examples use the bundled lab Maver X4 configuration. Use the
deployment configuration and calibration verified for the robot you are connecting to.
Preflight and robot sessions accept `--deployment-config` for another compatible
configuration.

## Quick start: drag the real robot's arms (after turning the Mac on)

Nothing has to be reinstalled after a restart. Every time, do these steps in order.

### A. Prepare the robot and the room

1. **Clear the space.** Nobody may stand within reach of the arms, and nothing fragile
   may be near them.
2. **Power on the robot** and wait about a minute for its controllers to start.
3. **Stand within reach of the robot's physical E-STOP** for the whole session.
   It is the only real emergency stop.

### B. Prepare the Mac

4. **Plug in the Mac's charger.** On battery the control loop can stall, and the robot
   then brakes. maver-mac refuses to start a session on battery.
5. **Turn Low Power Mode off:** System Settings → Battery → Low Power Mode → Never.
6. **Plug the robot's Ethernet cable** into the USB-C Ethernet adapter, and plug the
   adapter into the Mac.
7. **Close heavy apps** (video calls, games, big builds). The Mac's processor time
   matters for smooth control.

### C. Open Terminal and go to the project

8. Open **Terminal** (press Cmd+Space, type `Terminal`, press Return), then run:

   ```bash
   cd "/path/to/your/checkout/maver-mac"
   ```

### D. Find the adapter's name

9. Run:

   ```bash
   networksetup -listallhardwareports
   ```

   Find the block for the wired adapter and use the value on its `Device:` line.
   Replace `en5` in the examples with your device name. Check again if you change
   adapters or ports.

### E. Check everything (sends nothing to the robot)

10. Run:

    ```bash
    .venv/bin/maver-mac preflight -i en5
    ```

    Every line must say **PASS**. If one says FAIL, fix it and run preflight again:

    | FAIL line | What to do |
    |---|---|
    | `power` | Plug in the charger; turn Low Power Mode off. |
    | `ethernet link` | Check the adapter and cable, and that the robot is powered on. |
    | `ping ... controller` | Wait for the robot to finish starting; check the `-i` name. |
    | `robot SDK version` / `deploy ... research binding` | The software was changed; don't edit it, ask for help. |

### F. (Optional) Look before you move

11. To check the robot answers, without any way to move it:

    ```bash
    .venv/bin/maver-mac monitor -i en5 --seconds 10
    ```

    It shows lift height and joint angles. Every "session holder" should be `0 (free)`.

### G. Start the drag session

12. Run:

    ```bash
    .venv/bin/maver-mac robot drag -i en5 --execute --confirm-onsite-ready
    ```

13. Preflight runs again, then a safety checklist is printed. Check every item for
    real, then type `ready` and press Return. Anything else cancels and nothing starts.
14. After a few seconds the **3D window** opens and shows the robot in its real pose.
    In the Terminal you should see `You can control the arm now!` for both arms. The
    robot is now in HOLD: the arms keep still where they are.

### H. Drag an arm

15. **Double-click the red ball** at a hand to select that hand. This also enables it.
16. **Hold Ctrl and right-drag** to move that hand. The real arm follows slowly
    (about 0.1 m/s). **Start with small moves of a few centimetres.**
    Hold **Ctrl and left-drag** to rotate the hand.
17. **Let go of the mouse, or press Space:** the hand stops and holds.
18. To use the other hand, double-click its red ball.

### I. Finish

19. Press **Q** in the window, or close the window. The robot brakes and the session
    ends. Wait until the Terminal prints a summary that ends with `"status": "ok"`.
20. If something looks wrong at any moment, **press the physical E-STOP first** and
    think afterwards.

### If the session stops by itself

The window message and the Terminal say why. Most common:

* **`left parking/emergency stop is active` (or `right`).** An arm latched a stop after
  a communication timeout. Clear it, then start again from step 12:

  ```bash
  .venv/bin/python scripts/clear_arm_stop.py -i en5 --side left
  ```

  This only clears stops the robot marks as clearable by software, and sends nothing else.
* **`Control source stopped updating` / `Fresh feedback unavailable`.** The Mac fell
  behind for a moment and deploy braked the robot, as designed. Check the charger and
  Low Power Mode, close heavy apps, and start again from step 10.
* **`Startup lift ...` / `lift ... outside ... range`.** The lift is outside what deploy
  accepts. Lower it with Hexfellow's own lift control, then start again.

Every session's details are saved in `runs/robot_drag_<date>_<time>/`. `final.json` is
the summary.

## How it works (the short version)

Controlling a robot means running the same small job over and over, quickly:
read the joint angles, work out the next small move (*inverse kinematics*, or
"IK": which joint angles put the hand where you want it), and send it. deploy does
this 100 times a second in a **control** process, and a **backend** process
talks to the robot every 4 ms. Every frame has to be acknowledged by the robot side
before the next one is sent, and many watchdogs stop the robot if anything is late.

maver-mac **does not rewrite any of that**. It starts deploy's own control and
backend code, unchanged, and replaces only the parts that were Linux-only:

* **The way processes share data** (`topics.py`). deploy uses Linux semaphores; maver-mac
  plugs in macOS-compatible ones behind the same interface.
* **Three small in-memory substitutions** (`compat.py`), with no file edits: a diagnostics
  function that reads Linux CPU settings, the ZED/RealSense camera-SDK check (those SDKs
  don't exist for Apple Silicon, and maver-mac uses no cameras), and shadow-free drawing in
  the 3D window (it saves CPU).
* **The 3D window.** macOS only allows windows on a program's main thread, so it runs
  under `mjpython`. maver-mac switches to it automatically.
* **A web control panel and Python API** (`panel.py`, `api.py`). These replace deploy's
  dashboard and add base driving and scripted moves.

The safety rules are still deploy's:

* the research binding check;
* the SDK version pin (`hex-device==1.4.10`);
* joint, speed and acceleration limits;
* the 100 ms watchdogs and the "stop if feedback is stale" rule.

maver-mac adds a few rules of its own:

* a preflight check before every real-robot session;
* a typed safety checklist;
* base speed caps of 0.2 m/s and 0.2 rad/s by default;
* hand moves through the Python API (`move_to`, `move_by`, `run_waypoints`) at most 0.1 m/s and 23°/s by
  default. deploy's own limits on this robot are far higher (its motion profile allows 2 m/s), so without this cap a
  far target is reached as fast as the joints allow;
* base commands that expire after 0.2 s, so the robot stops if your script, browser
  or network goes quiet;
* the Mac is kept awake while a session runs.

**None of this is an emergency stop.** The robot's physical E-stop is the only one.

## Safety rules for real-robot sessions

1. Your supervisor is present for the first sessions.
2. Someone keeps a hand on the **physical E-stop** the whole time.
3. Nobody stands within reach of the arms or in the base's path.
4. Always run the motion in the simulator first (`sim`), then on the robot.
5. Plug in the Mac's charger and turn **Low Power Mode off** (System Settings → Battery).

## 1. Practise in the simulator

```bash
.venv/bin/maver-mac sim drag
```

A 3D window opens. These are deploy's own controls:

1. **Double-click a hand** to select it.
2. **Ctrl + right-drag** to move it, or **Ctrl + left-drag** to rotate it.
3. Let go, or press **Space**, to hold. Press **Q** or close the window to end the session.

```bash
.venv/bin/maver-mac sim api
```

The window shows the robot, and the control panel opens at http://127.0.0.1:8770/.
To drive the base, hold the arrow pad or the W/S/A/D/Q/E keys; the base stops as soon
as you let go. You can also run Python scripts against the same session (see section 4).

## 2. Connect the real robot

1. Plug an Ethernet cable from the robot into a USB-C/Thunderbolt Ethernet adapter on the Mac.
2. Find the adapter's name. Run `networksetup -listallhardwareports`, look for the
   adapter, and read its "Device" line (for example `en5`).
3. You don't need to configure an IP address. The robot uses IPv6 "link-local"
   addresses, which work on a direct cable.
4. Check everything:

```bash
.venv/bin/maver-mac preflight -i en5
```

Every line should say PASS: power, cable link, the three controllers (arm, lift, base)
answering, SDK version, and deploy's configuration plus research binding.

## 3. Watch the robot (no motion possible)

```bash
.venv/bin/maver-mac monitor -i en5
```

This shows joint angles, lift height and controller state every 0.5 s and logs them to
`runs/monitor_<time>/monitor.jsonl`. It opens the robot **read-only** and cannot send
commands. Do this first with a new setup.

## 4. Move the real robot

```bash
.venv/bin/maver-mac robot drag -i en5 --execute --confirm-onsite-ready
.venv/bin/maver-mac robot api  -i en5 --execute --confirm-onsite-ready --lift 0.30
```

Before anything starts, maver-mac runs preflight, shows the checklist and waits for you
to type `ready`.

* **Lift.** `--lift` moves the lift slowly (0.025 m/s) to a height between 0.002 and
  0.400 m at startup, then locks it. deploy only allows lift motion at startup.
* **Base caps.** `--base-speed` and `--base-yaw-rate` lower or raise the base caps,
  never above deploy's limits of 0.4 m/s and 0.25 rad/s.

**Move a hand by hand (api mode).** The control panel (http://127.0.0.1:8770/) has a "Move a hand" card: pick
left/right, then press and hold a direction button (or I/K forward/back, J/L left/right, U/O up/down). The hand moves
in a straight line at 1–5 cm/s (the server refuses any step over 5 mm per 0.1 s) and HOLDs when you let go. If the
arm stops following (blocked or out of reach) the target stops advancing. Orientation stays as it is; use `robot drag`
to turn a hand. Don't move a hand while a replay is streaming: press HOLD or Ctrl-C the replay first.

Python scripts work with any api session, simulated or real. See
`examples/wave_and_drive.py`:

```python
from maver_mac.api import MaverClient
robot = MaverClient()                    # finds the running session
robot.wait_until_running()
robot.move_by("right", dz=0.05)          # raise right hand 5 cm, wait until it gets there
robot.drive(vx=0.1, seconds=1.0)         # forward 0.1 m/s for 1 s, then stop
robot.hold()
```

Positions are in metres, in the robot base's frame: x forward, y left, z up.

`move_to` and `move_by` move the hand along a straight line at **0.1 m/s and 23°/s** at most (the defaults
`speed_m_s=0.1`, `speed_rad_s=0.4`). Pass other values to change them, never above what you have checked.

**Grippers.** maver-mac controls no gripper: not the GP80 (removed 2026-12-01), and not the UMI grippers 003L/003R
(see the [UMI driver notes](../umi_gripper_driver/README.md)). Drag mode never moves a gripper
(deploy's drag control leaves the jaws alone). In api mode, if the robot reports a gripper on either hand, arm
targets are **refused**. Every target carries a gripper value, so without this guard a configured GP80 would be
commanded closed on every move.

## 5. Replay a UMI recording (arms + UMI grippers 003L/003R)

`scripts/replay_umi.py` makes the robot repeat the hand and finger motions of a recorded UMI session. It doesn't use
cameras or force feedback ("open loop"), and there is no object to grasp: the robot moves in free air. The replay runs
10 times slower than the recording.

* **Arms:** each arm starts from wherever it is and copies the recorded hand's *motion* from there: the left hand
  drives the left arm, the right hand the right arm. "Forward" is the way the person's head faced at the start.
* **Grippers:** the recorded left gripper drives 003L, the right one drives 003R, finger by finger. The driver keeps
  every target just above finger contact (no squeezing) and caps finger speed at 30°/s.
* The lift and base don't move.

Use your own recording session directory, with one `data.mcap` per chunk
subdirectory. The setup script installs the MCAP reader.

The bundled driver facts and replay mapping describe the lab grippers 003L and
003R. Verify the hardware calibration and mounting before running gripper
motion. The [UMI driver notes](../umi_gripper_driver/README.md) describe the local
mounting file. The optional `scripts/mount_check.py` tool requires `ffmpeg` on
`PATH` with AVFoundation support and macOS camera permission for the terminal.
Allow at least 500 MB of free space on the volume holding the gripper logs.

To prepare the recording offline:

```bash
.venv/bin/python scripts/replay_umi.py prepare "/path/to/recording/session"
```

A full source pass writes `runs/replay_prep_<time>/trajectory.npz` and `report.json`.
Withheld intervals produce separate offline previews. See the decision file before using any output. Use `report <trajectory.npz> --start-at S --duration S` to look at
part of the recording (S is seconds of the *recording*).

On the real robot, do the steps in this order. Each one is a new kind of motion: do one, check its result, and only
then go on to the next.

1. Start an arm session in a first Terminal, **without `--lift`** (for steps 3 and 5: start `replay_umi.py run`
   first and the session when it says so):
   `.venv/bin/maver-mac robot api -i en5 --execute --confirm-onsite-ready`
   Check it answers (second Terminal): `.venv/bin/python -c "from maver_mac.api import MaverClient as M; print(M().state()['phase'])"`
2. A 2 cm test move of the right hand, up and back down:
   `.venv/bin/python -c "from maver_mac.api import MaverClient as M; r=M(); r.move_by('right', dz=0.02); r.move_by('right', dz=-0.02); r.hold()"`
3. A short arms-only replay (6 s of the recording = 1 min of replay), then the full one without `--duration`:
   `.venv/bin/python scripts/replay_umi.py run <trajectory.npz> --arms-only --duration 6 --confirm-onsite-ready`
4. Grippers only (no arm session needed):
   `.venv/bin/python scripts/replay_umi.py run <trajectory.npz> --grippers-only --jaws-empty`
5. Everything together: `.venv/bin/python scripts/replay_umi.py run <trajectory.npz> --jaws-empty --confirm-onsite-ready`

Start replay before the robot session. Loading libraries such as NumPy and SciPy
during a session can interrupt the control loop. Replay loads its dependencies
first, then prompts you to start the session.

Before anything moves, `run` prints where each arm will go and waits for you to type `ready`. **Ctrl-C** stops it:
the arms HOLD, the grippers open to 33° and turn their motors off. That is not an emergency stop; the physical E-STOP
is (it also cuts the grippers' power). If a gripper faults, or the arm session refuses three targets in a row, both
stop the same way. Each run writes `runs/replay_<time>/replay.jsonl` (commanded vs measured, 10 times a second) and
`final.json` (`"status": "ok"` when it reached the end).

Before anything moves, `run` checks the whole planned path: it refuses to start if a hand would have to move
faster than **0.15 m/s or 26°/s** (the replay's own cap; deploy would allow far more).

## 6. Find the bottle with the head camera (ArUco tag)

`scripts/bottle_vision.py` locates the water bottle in the robot base frame from the head ZED 2i, then feeds it to the
anchored replay (`--vision` instead of typing `--cap` / `--table-z`). It uses the camera only and never commands the
robot. Like the replay, run it while **no** robot session is running.

1. `.venv/bin/python scripts/bottle_vision.py sheet` writes `runs/bottle_sheet.pdf`. Print it at **100 %**
   (Actual size). The tag (DICT_4X4_50 id 0) must measure 80 mm and the bar 50 mm.
2. Lay the sheet flat on the table about 0.45 m in front of the robot. Stand the bottle on the circle. Turn the sheet so
   the tag is farther from the robot than the bottle. Check that both eyes see all four corners.
3. `.venv/bin/python scripts/bottle_vision.py see` lists every tag in view with its base-frame position. Use it to
   check the camera sees the sheet.
4. `.venv/bin/python scripts/bottle_vision.py locate --cap-height H`, where H is measured once: table top to the
   cap target height. It saves `runs/vision_<time>/bottle.json` and `overlay.jpg` (check that the red "cap" circle
   sits on the cap) and prints the table and cap position.
5. Replay with `--vision runs/vision_<time>/bottle.json --pad-z ...` (see section 5). The replay refuses if the
   file lists problems, or if the live lift differs by more than 5 mm from the lift height the bottle was located at.

### Supervised full-trajectory launcher

`scripts/run_now.py` expects a full audit in `runs/replay_filtered` or an explicit
`--prepared` directory. It refuses an already running replay server to avoid loading a
previous trajectory. Legacy NPZ files and preview-only exports fail the direct and
queued physical launch paths. Use the offline commands above for this take.
The measured table height sets base-frame z and stereo vision supplies x/y.

How it works:
- The raw stereo pair is rectified with the camera's factory calibration (`../configs/zed/SN32701991.conf`).
- The tag's corners are triangulated in both eyes, so the result doesn't depend on the printed size. A single-camera
  estimate is kept as a cross-check.
- The camera-to-robot transform comes from deploy's head calibration (a provisional fit, about 1–2 cm) and the URDF at
  the lift height.

## Where the logs go

Each session writes `runs/<kind>_<time>/`. The important files:

* `final.json`: overall result, fault (if any), and command counts.
* `control.jsonl`: one row per control step.
* `config.yaml`: the exact settings used.
* `component_health.json`.

`.venv/bin/python -m maver_mac.timing runs/<folder>` prints control-loop timing.

## Check timing on your Mac

Run `.venv/bin/python scripts/soak_sim.py --minutes 10` with the charger connected
and Low Power Mode off. Review the resulting `timing_report.json` for watchdog
faults and control-step latency under the conditions you plan to use. The lab's
qualification target was a fault-free 10-minute soak with a p99 step interval
below 12 ms.

## Troubleshooting

The real-robot night of 9–10 December 2026 (bottle replay: every fault seen and its fix, the one-command run `scripts/run_now.py`, the open 10 cm offset) is written up in [docs/2026-12-09_bottle_replay_night_log.md](docs/2026-12-09_bottle_replay_night_log.md).

| Message | What it means / what to do |
|---|---|
| `power: running on battery` / `Low Power Mode is ON` | Plug in the charger; turn Low Power Mode off. |
| `ping ... does not answer` | Check the cable, that the robot is powered on, and the interface name (`-i`). |
| `left parking/emergency stop is active` | An arm controller latched a stop (e.g. after a communication timeout). Run `.venv/bin/python scripts/clear_arm_stop.py -i en5 --side left` (only clears remotely-clearable stops, sends nothing else). |
| `Control source stopped updating` | The control loop fell behind and the robot side braked, as designed. Close other heavy apps and try again. |
| `Observation expired; reobserve` | A target was based on an old measurement (or the robot moved meanwhile). Send the command again. |
| `library not loaded: libpython3.10.dylib` | Start through `.venv/bin/maver-mac`, which sets the path for `mjpython`. |
| `research binding` FAIL | A protected deploy file was changed. Don't edit the binding or disable the check: restore the file. |

## Files

```
src/maver_mac/
  cli.py      commands, preflight, safety checklist
  session.py  starts deploy's components in separate processes, supervises, shuts down
  topics.py   macOS shared-memory "latest value" channels behind deploy's topic classes
  compat.py   the three in-memory substitutions explained above
  macos.py    thread priority, keep-awake, power / link / ping checks
  panel.py    local web panel + HTTP API (token-protected, 127.0.0.1 only)
  panel.html  the panel page
  api.py      MaverClient for Python scripts
  display.py  3D window for api mode
  monitor.py  read-only live view of the real robot
  timing.py   control-loop timing report
  replay.py   UMI recording -> slowed trajectory; streams it to the arms and grippers
scripts/      soak_sim.py (timing qualification), ik_speed.py (IK speed benchmark),
              replay_umi.py (replay a UMI recording, section 5)
examples/     wave_and_drive.py
tests/        automated tests (no robot needed)
```
