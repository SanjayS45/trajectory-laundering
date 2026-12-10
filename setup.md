# setup.md: open a water bottle with the Hexfellow, step by step

This guide takes you from "robot switched off" to "the robot replays a person opening a bottle cap,
on a real bottle on a table". It assumes you have never done any of it before. Do the parts **in order**
and don't skip the checks. Each part ends with a **✅ Done when** line. If you don't get that result,
stop and use the **If it goes wrong** box below it.

> **Read this first: what this can and can't do today (2026-12-09).**
> - Proven on this robot (12/8): replaying recorded UMI session 2 **in free air**, 10× slower, arms and
>   grippers, with no faults.
> - **Never tried on hardware:** the bottle-anchored replay (`--cap`), grip mode while replaying (`--grip`) and
>   the table guard (`--table-z`). The code exists and refuses unsafe runs, but today is its first real test.
>   Treat every step from Part 7 onward as an experiment.
> - It is **open loop**: the robot replays the person's motion and does not look at the bottle while it moves.
>   Getting a cap to turn depends on placing the bottle precisely (Part 6).
> - Use an **empty plastic bottle with the cap already loosened** for every test today.

---

## The one safety rule

Someone stands with a hand on the robot's **physical red E-STOP** whenever anything can move. If anything
looks wrong, **press it first and think afterwards**. Ctrl-C, Q and closing a window only *brake* the
software; they are not an emergency stop. The E-stop also cuts power to the grippers, which drops whatever
they hold.

Also: **a lab supervisor must be present** for the first sessions (the software asks you to confirm this).

---

## Part 0: What you need

**Hardware (all in the lab):**

| Item | Notes |
|---|---|
| Hexfellow Maver X4 robot | Two 7-joint arms, a lift, a wheeled base. Fully charged. |
| UMI grippers **003L** (on the LEFT arm) and **003R** (on the RIGHT arm) | Already mounted. The software assumes exactly this left/right assignment. |
| The grippers' USB cables | Run from the grippers to the Mac (through a hub if needed). |
| Robot Ethernet cable + **USB-C Ethernet adapter** | The Mac talks to the robot over this wire. |
| **Apple Silicon Mac** (M1/M2/M3/M4) + its **charger** | The Mac *is* the robot's brain during a session. It must be plugged in. |
| A sturdy table | You'll measure its height, so a flat, level top. |
| **Empty plastic water bottle**, cap loosened by hand | Loosen it about half a turn so it turns easily. |
| Tape measure (metric) and masking tape | For measuring positions and marking the bottle's spot. |
| A second person | One runs the Mac, one guards the E-stop. |

**Data (from the team, not in git):**

- The UMI recording folder for **UMI005, session 2** (`20261121T223458Z`). It's a folder of chunk folders,
  each holding a `data.mcap`. Ask Maxwell for it, or download it from
  `gs://gradient-umi-gripper-data/C106a/UMI005/` with an account that can read the bucket. Copy it onto the
  Mac before you go, for example to `~/umi/UMI005_20261121T223458Z`.

---

## Part 1: Install the software on the Mac (once, ~15 min, do it BEFORE the lab if you can)

Skip this part if `robot/maver-mac/.venv` already exists on your Mac and Part 1's check passes.

1. Open **Terminal** (press Cmd+Space, type `Terminal`, press Return). You type every command below into it
   and press Return.
2. Install Apple's compiler tools (a window pops up, click Install and wait):
   ```bash
   xcode-select --install
   ```
   If it says "already installed", that's fine.
3. Install `uv`, the Python installer the setup uses:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Then **close Terminal and open a new one** so it can find `uv`.
4. Get the project. If the folder is already on the Mac, just go into it. Otherwise clone it:
   ```bash
   cd ~/Documents
   git clone https://github.com/SanjayS45/trajectory-laundering.git
   cd trajectory-laundering
   ```
   (If you already have it at `~/Documents/Fa26_Classes/EECS106A/Final-Project`, `cd` there instead and run `git pull`.)
5. Download the robot's control software (a git "submodule", about 110 MB):
   ```bash
   git submodule update --init robot/hexfellow-deploy-106
   ```
6. Run the setup script (5–10 minutes):
   ```bash
   cd robot/maver-mac
   bash setup-macos.sh
   ```
7. Check that the install works:
   ```bash
   .venv/bin/python -m pytest -q
   ```

✅ **Done when** the setup ends with `Setup complete` and the tests end with `passed` (no `failed`).

> **If it goes wrong**
> - `Install the Xcode Command Line Tools…`: step 2 didn't finish. Run it again.
> - `Install uv…`: open a new Terminal window (step 3), then rerun.
> - `Missing hexfellow-deploy-106 next to maver-mac`: step 5 didn't run. Run it from the repo root.
> - `Run setup from a native arm64 terminal`: your Terminal runs under Rosetta. In Finder, open
>   Applications → Utilities, right-click Terminal → Get Info, untick "Open using Rosetta", and reopen it.

From now on, **every command is run from `robot/maver-mac`** unless the step says otherwise.

---

## Part 2: Practise in the simulator (5 min, no robot needed)

This lets you see what the arms do before touching hardware.

```bash
.venv/bin/maver-mac sim drag
```

A 3D window opens with the robot. **Double-click the red ball** at a hand to select it, then **hold Ctrl and
right-drag** to move the hand (Ctrl + left-drag rotates it). Press **Q** to quit.

✅ **Done when** you have moved both simulated hands and quit cleanly.

---

## Part 3: Prepare the recording (on the Mac, before the robot session, ~2 min)

This turns the recorded human demo into robot motion. It's computer-only and moves nothing. **Always do it
before starting a robot session**: it loads heavy libraries, and doing that while a session runs has made
the robot brake (it happened four times on 12/8).

```bash
.venv/bin/python scripts/replay_umi.py prepare ~/umi/UMI005_20261121T223458Z --out runs/replay_prepared
.venv/bin/python scripts/replay_umi.py report runs/replay_prepared/trajectory.npz --duration 18
```

Replace `~/umi/UMI005_20261121T223458Z` with wherever you copied the recording.

What's in this recording (from the fingertip-force sensors):

| Recording time | Left gripper (holds) | Right gripper (twists) |
|---|---|---|
| 3–14 s | **holds the bottle** (up to 7.9 N) | **twists the cap open** at 7–15 s (up to 12.8 N) |
| 16–23 s | short touches | short touches |
| 42–61 s | **holds the bottle** | **twists the cap closed** at 50–59 s |

The replay runs **10× slower**, so 1 s of recording takes 10 s on the robot. Durations you pass on the
command line (`--duration`, `--start-at`) are in **recording seconds**.

✅ **Done when** `runs/replay_prepared/trajectory.npz` exists and the report prints without errors.

---

## Part 4: Power up and connect (every session, ~5 min)

1. **Clear the space**: nobody within reach of the arms, nothing fragile nearby.
2. **Power on the robot.** Wait about a minute for its controllers to start.
3. **E-stop person in position**, hand on the E-stop.
4. **Mac on its charger.** Turn **Low Power Mode off**: System Settings → Battery → Low Power Mode → Never.
5. **Close heavy apps** (Zoom, games, browsers with many tabs).
6. Plug the robot's **Ethernet cable** into the USB-C adapter and the adapter into the Mac.
7. Plug the **grippers' USB** into the Mac.
8. Find the adapter's name:
   ```bash
   networksetup -listallhardwareports
   ```
   Find the block for your USB Ethernet adapter (e.g. "USB 10/100/1000 LAN") and note its `Device:` value,
   like `en5` or `en13`. **Below, replace `en5` with yours.**
9. Run the preflight check (it sends nothing to the robot):
   ```bash
   .venv/bin/maver-mac preflight -i en5
   ```
10. Optional, read-only look at the robot (it can't move anything):
    ```bash
    .venv/bin/maver-mac monitor -i en5 --seconds 10
    ```

✅ **Done when** every preflight line says **PASS**, and the monitor shows joint angles with every
"session holder" at `0 (free)`.

> **If it goes wrong**
>
> | FAIL line | Fix |
> |---|---|
> | `power` | Plug in the charger; turn Low Power Mode off. |
> | `ethernet link` | Reseat the cable and adapter; check the robot is on. |
> | `ping ... controller` | Wait another minute for the robot to boot; double-check the `-i` name. |
> | `robot SDK version` / `research binding` | Software files were changed. Don't edit them; re-clone. |
> | `left/right parking/emergency stop is active` | Run `.venv/bin/python scripts/clear_arm_stop.py -i en5 --side left` (or `right`). |

---

## Part 5: Check the grippers (~5 min, jaws EMPTY)

The grippers are driven by their own USB driver. Check them one at a time.

1. Connect and run every startup check. **Motors stay off:**
   ```bash
   .venv/bin/python scripts/gripper_test.py check
   ```
2. Open each gripper wide (no closing at all):
   ```bash
   .venv/bin/python scripts/gripper_test.py open --only 003L
   .venv/bin/python scripts/gripper_test.py open --only 003R
   ```
3. Small real moves, with empty jaws:
   ```bash
   .venv/bin/python scripts/gripper_test.py move --jaws-empty
   ```
4. **Force sensors (needed for grip mode, Part 9).** Watch each gripper's load cells for 30 s, first with
   nothing touching, then pressing a fingertip gently:
   ```bash
   .venv/bin/python scripts/loadcell_watch.py --only 003L --seconds 30
   .venv/bin/python scripts/loadcell_watch.py --only 003R --seconds 30
   ```

✅ **Done when** `check` passes for both, both open, `move` finishes and parks open, and the load cells read
about **0 N** untouched and rise when you press.

> **If it goes wrong**
> - A gripper isn't found: replug its USB, then retry `check`.
> - `no mounting file`: the driver needs `configs/umi_mount.json` in `robot/`, recording which gripper is
>   left/right and its `shear_sign`. The lab Mac from 12/8 has one; copy it from there. Don't guess it.
> - The load cells read nonsense (far from 0, or not reacting): **skip grip mode** (Part 9). Run Parts 7–8
>   with `--jaws-empty` only, and note it for the team.
> - ⚠️ The gripper driver has **no hardware watchdog**. If the program or USB dies with motors on, the servos
>   hold full force until the E-stop cuts 12 V. Keep the E-stop guarded.

---

## Part 6: Set up the table and bottle, and measure (~15 min)

The replay places the recorded hands **relative to the cap**, so these numbers decide whether the fingers
land on the bottle. Measure carefully, in **metres**, in the **robot's base frame**:

- **x** = forward from the robot (the direction it faces),
- **y** = to the robot's **left**,
- **z** = up. The origin is the robot base's reference point; use the same point the lab used on 12/8
  (ask Maxwell). If nobody knows it, use the centre of the base between the wheels at floor level, and say so
  in your notes.

1. **Table.** Put it in front of the robot, centred between the two arms. Measure the **table top height**
   from the floor → this is `--table-z` (e.g. `0.75`).
2. **Bottle spot.** Stand the empty bottle **35–45 cm in front of the robot, centred (y ≈ 0)**. Mark around
   its base with masking tape so you can put it back in exactly the same place.
3. **Cap centre.** Measure the cap's centre: x forward, y left, z = height of the cap's middle above the
   floor (table height + bottle height − about 1 cm). Write down `X Y Z`, e.g. `0.42 0.00 0.92`.
4. **Finger-pad offset (`--pad-z`).** On the robot, measure from the arm's **flange** (the metal plate the
   gripper bolts onto) straight out to the **centre of the finger pads**. Subtract `0.130`. Example: 0.205 m
   measured → `--pad-z 0.075`. (The control software still assumes the old GP80 gripper's 0.130 m.)
5. **Lift.** Leave the lift where it is (it sits at about 0.42 m). **Do not pass `--lift`**: the
   software only accepts lift targets up to 0.40 m.

✅ **Done when** you have four numbers written down: `--table-z`, the cap's `X Y Z`, and `--pad-z`.

---

## Part 7: Free-air rehearsal (repeat 12/8's working run, ~10 min, NO bottle)

This proves today's setup works before anything gets near a bottle. Take the bottle **off** the table.

You need **two Terminal windows**, both in `robot/maver-mac`.

**Order matters: start the replay (Terminal 2) first; it loads its libraries, then asks you to start the
robot session.** (`replay_umi.py` refuses to start if a session is already running.)

1. **Terminal 2:** start a short replay of the first 6 recording seconds, arms only:
   ```bash
   .venv/bin/python scripts/replay_umi.py run runs/replay_prepared/trajectory.npz --arms-only --duration 6 --confirm-onsite-ready
   ```
   It loads, then tells you to start the robot session. Leave it waiting.
2. **Terminal 1:** start the robot session (**no `--lift`**):
   ```bash
   .venv/bin/maver-mac robot api -i en5 --execute --confirm-onsite-ready
   ```
   Read the printed safety checklist. When **every** item is true, type `ready` and press Return. Wait until
   the robot is holding still.
3. **Terminal 2:** it now prints where each arm will go and asks for `ready`. Check that the motion looks
   small and sensible, then type `ready`. 6 recording seconds take about 1 minute.
4. Then the grippers alone (no arm session needed):
   ```bash
   .venv/bin/python scripts/replay_umi.py run runs/replay_prepared/trajectory.npz --grippers-only --jaws-empty
   ```
5. Then both together, first 18 recording seconds (~3 min):
   ```bash
   .venv/bin/python scripts/replay_umi.py run runs/replay_prepared/trajectory.npz --jaws-empty --duration 18 --confirm-onsite-ready
   ```

**To stop at any time:** Ctrl-C in Terminal 2. The arms HOLD, and the grippers open and turn off. The robot
session keeps running; end it with Ctrl-C in Terminal 1 when you're finished.

✅ **Done when** each run ends with `"status": "ok"` (also saved in `runs/replay_<time>/final.json`).

> **If it goes wrong**
> - `A maver-mac robot session is running…`: you started Terminal 1 first. Ctrl-C it, then do step 1 first.
> - `Control source stopped updating` / the robot brakes: the Mac fell behind. Check the charger and Low
>   Power Mode, close apps, and restart the session.
> - `refused, nothing moved: …` too fast: the path exceeds the replay's own cap (0.15 m/s, 26°/s). Use a
>   shorter `--duration` or `--start-at` to skip that part.
> - The right arm stops short at its highest reaches (up to 6 cm): known on 12/8, caused by a joint limit.
>   Add `--scale 0.8` (free-air only).

---

## Part 8: Bottle-anchored rehearsal (NO bottle yet, then stop before contact)

Now the replay is placed around **where the bottle will be**, using your Part 6 numbers. First run it with
the bottle **absent**, so a mistake hits air.

1. **Terminal 2** (fill in your numbers):
   ```bash
   .venv/bin/python scripts/replay_umi.py run runs/replay_prepared/trajectory.npz \
     --cap 0.42 0.00 0.92 --pad-z 0.075 --table-z 0.75 \
     --jaws-empty --start-at 3 --duration 11 --confirm-onsite-ready
   ```
   Before anything moves, it prints the cap position, where the left pads will hold, and **how far above the
   table each hand's lowest point is**. It **refuses** (and moves nothing) if a target goes into the table or
   is out of reach.
2. **Terminal 1:** start the robot session as in Part 7 when told to, then type `ready` in Terminal 2.
3. Watch: the arms first rise 15 cm above the table, move across, then follow the recording. **Check by
   eye** that the right fingers arrive where the cap would be, and the left fingers where the bottle body
   would be, pointing the right way.
4. If the fingers point the wrong way or land in the wrong place, **stop**. Re-measure Part 6. If they are
   rotated about the vertical, try `--yaw 10` or `--yaw -10` (degrees). If they're too high or low, try
   `--hold-below` (default 0.10 m below the cap).

✅ **Done when** it ends `"status": "ok"` and, by eye, both hands arrive around the empty bottle spot at the
right times, without coming near the table.

> **If it refuses:** `--cap needs --pad-z … and --table-z`: add both. `… not reachable everywhere`: move the
> bottle 2–3 cm closer to the robot (re-measure the cap), or try a small `--yaw`. `--scale does not apply…`:
> remove `--scale`.

---

## Part 9: Hold the bottle (first contact)

Put the **empty bottle with a loosened cap** on its taped spot.

**Grip mode** lets a gripper close on an object and hold it with a limited force. Without it, a finger that
gets blocked by the bottle trips a driver safety stop in about 0.5 s. **Remember: any gripper fault opens
BOTH grippers** and drops the bottle, so only test where a drop is harmless.

1. Only the "grab and hold" part, recording seconds 3–7:
   ```bash
   .venv/bin/python scripts/replay_umi.py run runs/replay_prepared/trajectory.npz \
     --cap 0.42 0.00 0.92 --pad-z 0.075 --table-z 0.75 \
     --grip 6 --jaws-empty --start-at 3 --duration 4 --confirm-onsite-ready
   ```
   `--grip 6` limits the squeeze to 6 N (the maximum allowed is 10; the person used up to 7.9 N). `--jaws-empty`
   is still required: it confirms the jaws are empty *at startup*.
2. Start the robot session in Terminal 1 when told, then type `ready`.

✅ **Done when** the left gripper closes on the bottle and holds it without a fault, and the bottle stays
upright.

> **If it goes wrong:** the fingers miss → re-measure the cap, adjust `--yaw`/`--hold-below`, and rerun.
> `has no recorded forces: prepare it again` → rerun Part 3. The bottle tips → lower `--grip`, check that the
> bottle is exactly on its tape, and try `--hold-below 0.08`.

---

## Part 10: Twist the cap (the goal)

1. Hold plus twist open, recording seconds 3–15 (~2 min):
   ```bash
   .venv/bin/python scripts/replay_umi.py run runs/replay_prepared/trajectory.npz \
     --cap 0.42 0.00 0.92 --pad-z 0.075 --table-z 0.75 \
     --grip 8 --jaws-empty --start-at 3 --duration 12 --confirm-onsite-ready
   ```
2. If the cap turned, try 3–23 s (twist, then set the cap down), then the full recording (drop `--start-at`
   and `--duration`; about 10 minutes, ending with the cap screwed back on at 50–59 s).

Expect this to be the hardest step. Open loop, the cap only turns if the right fingers sit on the cap within
a few mm, squeeze enough not to slip, and turn far enough. The driver also caps finger speed at 30°/s,
slower than the person's twist, so the robot's twist may come out smaller.

✅ **Done when** the loosened cap **turns at least once** without dropping the bottle. That's the demo result.

**Film every attempt** (phone on a tripod). Even a partial turn is demo material.

---

## Part 11: Finish

1. Ctrl-C in Terminal 2 if a replay is running, then Ctrl-C in Terminal 1 to end the robot session. Wait for
   `"status": "ok"`.
2. Power the robot down if you're done for the day.
3. Keep the logs: every run is in `robot/maver-mac/runs/`. `replay_<time>/final.json` is the summary and
   `replay.jsonl` holds commanded vs measured motion. Zip the folder and share it with the team.
   **Note your Part 6 numbers and which `--yaw`/`--hold-below` worked.**

---

## Cheat sheet

```bash
cd robot/maver-mac
networksetup -listallhardwareports                       # find enX
.venv/bin/maver-mac preflight -i en5                     # must be all PASS
.venv/bin/python scripts/gripper_test.py check           # grippers, motors off

# Terminal 2 FIRST, then Terminal 1 when it asks:
.venv/bin/python scripts/replay_umi.py run runs/replay_prepared/trajectory.npz \
  --cap X Y Z --pad-z P --table-z T --grip 8 --jaws-empty --start-at 3 --duration 12 --confirm-onsite-ready
.venv/bin/maver-mac robot api -i en5 --execute --confirm-onsite-ready   # Terminal 1, no --lift

# stop: Ctrl-C (software brake)   EMERGENCY: physical E-stop
.venv/bin/python scripts/clear_arm_stop.py -i en5 --side left          # clear a latched arm stop
```

## What's real vs. untested (so you can explain it at the demo)

| Piece | Status |
|---|---|
| Robot control from the Mac (`maver-mac`) | Works on hardware; free-air replay done 12/8 |
| Gripper driver, open/close/shear | Works on hardware |
| Load cells → grip mode | Code present; **calibration not yet validated** |
| Bottle-anchored placement (`--cap`, `anchor.py`) | Code present; **first hardware test today** |
| Table guard (`--table-z`) | Code present; refuses runs whose targets go into the table |
| Gripper pointing direction | Estimated from camera data (`anchor.py`); **confirm by eye in Part 8** |
| Closed-loop (camera/force feedback during the twist) | Not built; next stage if open-loop fails |
