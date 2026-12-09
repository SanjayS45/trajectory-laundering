# maver-mac — control the Maver X4 from this Mac over Ethernet

`hexfellow-deploy-106` is the lab's control software for the customised Maver X4
(swerve base, Theta lift, two Archer X7 arms). It only runs on Ubuntu.
**maver-mac** runs that same software on macOS (Apple Silicon), with extra tools:

| What you can do | Command |
|---|---|
| Practise safely in the simulator | `maver-mac sim drag` / `maver-mac sim api` |
| Check the Mac, cable and robot before a session | `maver-mac preflight -i en5` |
| Watch the real robot live, **with no way to move it** | `maver-mac monitor -i en5` |
| Drag the robot's hands with the mouse (like deploy) | `maver-mac robot drag -i en5 --execute --confirm-onsite-ready` |
| Drive the base, set the lift height, run Python scripts | `maver-mac robot api -i en5 --execute --confirm-onsite-ready [--lift 0.30]` |

## Quick start: drag the real robot's arms (after setup)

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
   cd /path/to/hexfellow_on_mac/maver-mac
   ```

### D. Find the adapter's name

9. Run:

   ```bash
   networksetup -listallhardwareports
   ```

   Find the block for the USB Ethernet adapter. On this Mac it is
   `Hardware Port: AX88179A`. The line under it, `Device: en13`, is the name to use.
   It was `en13` on 2026-12-07, but it **can change** if you use another USB-C port or
   another adapter, so check it each time. The commands below use `en13`; replace it if
   yours differs.

### E. Check everything (sends nothing to the robot)

10. Run:

    ```bash
    .venv/bin/maver-mac preflight -i en13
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
    .venv/bin/maver-mac monitor -i en13 --seconds 10
    ```

    It shows lift height and joint angles. Every "session holder" should be `0 (free)`.

### G. Start the drag session

12. Run:

    ```bash
    .venv/bin/maver-mac robot drag -i en13 --execute --confirm-onsite-ready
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
  .venv/bin/python scripts/clear_arm_stop.py -i en13 --side left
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

## One-time setup on Apple Silicon macOS

The included `hexfellow-deploy-106` folder provides the deployment software.
The UMI recordings used by the replay examples are also not included. Install Python
3.10, the `uv` package manager, and the Xcode Command Line Tools (`xcode-select --install`)
before running the following commands from the repository root:

```bash
cd maver-mac
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python "cmeel-eigen>=3.4,<3.5" "hex-device==1.4.10"
uv pip install --python .venv/bin/python -e "../hexfellow-deploy-106[sim,dev]" -e .
# Build deploy's collision kernel (a small C++ add-on deploy requires).
# The `env -u ...` part matters: Homebrew LLVM paths in the shell profile break the build.
cd ../hexfellow-deploy-106
env -u CPLUS_INCLUDE_PATH -u LIBRARY_PATH ../maver-mac/.venv/bin/python setup.py -q build_ext --inplace
cd ../maver-mac && .venv/bin/python -m pytest -q tests     # run the test suite
```

Notes:

* **The SDK version must be exactly 1.4.10.** deploy relies on internals of that version.
  Never install the `hex_device_python` folder (1.4.14) into this environment.
* **Nothing in `hexfellow-deploy-106` is edited.** The build only adds ignored files:
  `build/`, `*.egg-info`, and the kernel `.so`.

The commands below start with `.venv/bin/maver-mac`. Typing
`source .venv/bin/activate` first lets you write just `maver-mac`.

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

**Grippers.** maver-mac controls no gripper: not the GP80 (removed 2026-12-01), and not the UMI grippers 003L/003R
(those have their own driver, `../umi_gripper_driver`). Drag mode never moves a gripper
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

First, on the computer only (needs `uv pip install --python .venv/bin/python mcap` once; already done here):

```bash
.venv/bin/python scripts/replay_umi.py prepare ../UMI005_data/UMI005_first_3_files/20261121T223458Z
```

This writes `runs/replay_prep_<time>/trajectory.npz` and prints a report: how far each hand travels, and how often
the motion would exceed the robot's speed limits. Use `report <trajectory.npz> --start-at S --duration S` to look at
part of the recording (S is seconds of the *recording*).

On the real robot, do the steps in this order. Each one is a new kind of motion: do one, check its result, and only
then go on to the next.

1. Start an arm session in a first Terminal, **without `--lift`**:
   `.venv/bin/maver-mac robot api -i en13 --execute --confirm-onsite-ready`
   Check it answers (second Terminal): `.venv/bin/python -c "from maver_mac.api import MaverClient as M; print(M().state()['phase'])"`
2. A 2 cm test move of the right hand, up and back down:
   `.venv/bin/python -c "from maver_mac.api import MaverClient as M; r=M(); r.move_by('right', dz=0.02); r.move_by('right', dz=-0.02); r.hold()"`
3. A short arms-only replay (6 s of the recording = 1 min of replay), then the full one without `--duration`:
   `.venv/bin/python scripts/replay_umi.py run <trajectory.npz> --arms-only --duration 6 --confirm-onsite-ready`
4. Grippers only (no arm session needed):
   `.venv/bin/python scripts/replay_umi.py run <trajectory.npz> --grippers-only --jaws-empty`
5. Everything together: `.venv/bin/python scripts/replay_umi.py run <trajectory.npz> --jaws-empty --confirm-onsite-ready`

**Don't run other heavy programs on the Mac during a robot session.** On 2026-12-08 a few seconds of number
crunching in another program made the robot time out (`API communication timeout`, or `Fixed lift brake lost or
measured lift moved` with the lift standing still) three times. Since then every thread of the session's robot
processes runs at macOS's top priority, and `replay_umi.py` does its heavy preparation at background priority.

Before anything moves, `run` prints where each arm will go and waits for you to type `ready`. **Ctrl-C** stops it:
the arms HOLD, the grippers open to 33° and turn their motors off. That is not an emergency stop; the physical E-STOP
is (it also cuts the grippers' power). If a gripper faults, or the arm session refuses three targets in a row, both
stop the same way. Each run writes `runs/replay_<time>/replay.jsonl` (commanded vs measured, 10 times a second) and
`final.json` (`"status": "ok"` when it reached the end).

Session 2 of UMI005 (10x slower, 10.8 min): the hands move at most 25 cm from where they start, at 0.015 m/s or less
(95% of the time), so the arms can follow closely. The right gripper's fingers are still faster than 30°/s 7% of the
time, and its shear (sideways tilt, up to ±40°) is trimmed to the fingers' limits 16% of the time. At those moments
the fingers lag a little or tilt less than recorded. The left controller lost position tracking for 0–3.0 s and
25.0–26.7 s of the recording; those stretches are filled with a smooth straight move.

## Where the logs go

Each session writes `runs/<kind>_<time>/`. The important files:

* `final.json`: overall result, fault (if any), and command counts.
* `control.jsonl`: one row per control step.
* `config.yaml`: the exact settings used.
* `component_health.json`.

`.venv/bin/python -m maver_mac.timing runs/<folder>` prints control-loop timing.

## Timing on this Mac (read before using the real robot)

**Status (2026-12-07):** the first real-robot drag session worked: 159 s, no fault, both arms
dragged. On the robot, steps were typically 11.5 ms apart (worst 26 ms); the robot confirmed
each command in about 4.7 ms. The simulator soak below misses the strict 12 ms p99 target;
the supervisor accepted that for drag sessions. Base driving, lift and the Python API are
not yet tested on the real robot.

The plan's rule before any real-robot motion was a 10-minute simulator soak
(`.venv/bin/python scripts/soak_sim.py --minutes 10`) with no fault and a control-step
interval p99 below 12 ms. Results on this M1:

| Measurement | On battery, Low Power Mode on | On charger, Low Power Mode off |
|---|---|---|
| Soak length | faulted after 96 s | **11 min, no fault, all 51,623 frames accepted** |
| IK work per step: typical / p99 / worst | 4.1 / 6.4 / 57 ms | 3.8 / 6.7 / 13 ms |
| Step interval (target 10 ms): typical / p99 / worst | 13 / 15.7 / 72 ms | 12.9 / **16.4** / 22 ms |

The step interval is still above 12 ms. Each step waits for the robot side to acknowledge
the previous one, and the IK solve is slower here than on deploy's Ubuntu PC (about
4 ms instead of about 2 ms). So the loop runs at about 77 steps per second instead of 100.
deploy brakes the robot if a step is more than 100 ms late; the worst step seen was 22 ms.

**Always use the charger and turn Low Power Mode off.** On battery, the control loop
stalled long enough for deploy's watchdog to brake the robot.

Separate observation: late in the soak, deploy's IK sometimes would not bring the left
hand back down its last 4–5 cm ("boundary_constraints_infeasible", then "tracking
stalled"). It held the arm still each time, which is the safe behaviour, and the session
carried on. These were scripted test moves, not a timing problem.

## Troubleshooting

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
tests/        40 tests (no robot needed)
```
