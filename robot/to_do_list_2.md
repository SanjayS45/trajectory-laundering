# To-do list 2: replay "open a bottle" on the real robot, with a real bottle on a table

Goal: the Maver X4's two arms and the UMI grippers 003L/003R repeat UMI005 session 2 ("Open bottles") and actually
open a bottle that stands on a table in front of the robot.

This is a research plan and a snapshot of one robot's progress on 2026-12-08, not a procedure for handling a bottle today. The current replay is open loop and requires empty jaws. Table guarding, bottle alignment, tip correction and replay grip mode described below are proposed work, not implemented protections. Measurements and test results apply only to the original setup.

For macOS installation and free-air replay, see the [maver-mac guide](maver-mac/README.md) and [replay notes](notes/controlling_robot_progress_dec_8.md). Recordings and calibration are not included. Verify hardware identities and limits for your own robot. Use simulation first and keep the physical E-stop accessible.

## Where we were (2026-12-08)

Done and working (see `maver-mac/README.md` section 5, `maver-mac/scripts/replay_umi.py`):

- Session 2 replays in **free air**, 10x slower: arms for the full 10.8 min, arms + grippers for the first 3 min,
  no fault, arms within about 1–2 cm of the recorded motion, grippers within about 1° (opening).
- Safety pieces are in place: speed caps (replay ≤ 0.15 m/s, API moves 0.1 m/s), fault reporting, and the rule
  "start the replay before the robot session" (starting big programs during a session faults it).

What session 2 actually contains (from the recording's fingertip forces):

| Recording time | Left gripper (003L) | Right gripper (003R) |
|---|---|---|
| 3–14 s | **holds the bottle** (up to 7.9 N) | **twists the cap open** (7–15 s, up to 12.8 N) |
| 16–23 s | short touches (cap down, bottle down) | short touches |
| 27–35 s | holds (up to 5 N) | — |
| 42–61 s | **holds the bottle** (up to 7.7 N) | **twists the cap closed** (50–59 s, up to 7.2 N) |

So both hands matter: the left holds, the right twists.

What is still missing for a real bottle:

1. The grippers point **the wrong way**. The replay copies motion only, so they kept the robot's resting direction
   (pointing down) instead of the person's direction (toward an upright bottle).
2. The replay is placed **relative to wherever the hands start**, not relative to the bottle. Nothing ties the
   recorded bottle position to the real bottle on the table.
3. The grippers **can't hold anything yet**. A finger blocked by an object trips a driver safety stop in about
   0.5 s, unless the driver's *grip mode* is on. Grip mode needs working load cells (zero and span).
4. The robot doesn't know about the **table**: nothing stops a hand from being sent into it.
5. deploy's gripper tip point (TCP) is set up for the old **GP80** gripper, not the UMI gripper.

---

## Steps

Each step says what to do, why, and when it counts as done. Steps 1–6 include measurement, software work, calibration, and supervised hardware checks. Steps 7–10 depend on completing and validating the proposed changes; they are not supported by the current replay. Obtain onsite supervision for hardware tests and keep the physical E-stop accessible.

### 1. Find which way the person's grippers pointed (computer + documents)

**Why.** To point the robot's grippers at the bottle the way the person did.

**What.** The recording tracks the hand-held *controller*, which is fixed to the UMI gripper at an angle that is not in
the data. Find that fixed angle (the "controller-to-gripper mounting"), in this order of preference:

1. The original `henry_policy` project (its UMI docs or configs), or the people who built the rig.
2. A short **calibration recording** with the same rig: hold each UMI gripper still for 5 s in 3 known directions
   (pointing forward and level; pointing straight down; pointing left), fingers closing left–right.
   From that, the mounting can be calculated.
3. As a cross-check only: the gripper camera's motion sensor shows which way is down (tilt, not the full direction).

**Done when.** For each hand, at the moments it grips the bottle (table above), we can say "the fingers pointed
forward/down/sideways by so many degrees", and it matches what the video from the gripper cameras shows.

### 2. Define the UMI gripper's real tip point on the robot (tape measure + computer)

**Why.** The robot turns the hand around deploy's GP80 tip point. With the UMI gripper fitted, the fingertips are
somewhere else, so every recorded wrist turn would also shift the fingertips.

**What.** Measure, on each arm, where the UMI fingertip centre sits relative to the arm's flange (distance along the
flange axis, and any sideways offset or rotation). In maver-mac (deploy stays unchanged), convert each desired
*fingertip* pose into the pose deploy expects for its own tip point before sending it.

**Done when.** A slow 20° wrist turn about the new tip point (on the robot, supervised) keeps the fingertips within
about 1 cm of where they started.

### 3. Turn on the load cells for 003L/003R (computer + grippers on the bench or robot)

**Why.** Grip mode (step 4) and every force check need real fingertip forces. The load-cell zero/span calibration still needs to be established and validated for the hardware.

**What.** Establish and validate load-cell zeros and spans for each sensor using the driver and the calibration procedure for your hardware. The bridge uses `configs/gripper_spans.json` and a state directory; see `umi_gripper_driver/umi_bridge.py` and `umi_gripper_driver/loadcells.py`. Create a mounting file with hand and `shear_sign` as described in [the gripper driver notes](umi_gripper_driver/README.md). It is not needed for the current replay, but grip mode and any
later policy work expect it.

**Done when.** With the fingers open, both tips read about 0 N. Pressing a tip with a known weight reads the right
value (within about 0.5 N).

### 4. Add grip mode to the replay (computer, tests with the software grippers)

**Why.** To hold the bottle and the cap instead of tripping a stop.

**What.** Run the replay's grippers with the driver's grip mode (`DriverConfig.grip`) and the load cells attached.
Grip mode squeezes a little past the recorded opening and limits the force (default 8 N). The recording's grips
went up to 12.8 N on the right (cap twist), so decide the force limit with the supervisor. Remember: **every gripper
fault opens both grippers and drops what they hold**, so test only where a drop is harmless.

**Done when.** Software-gripper tests pass with a simulated object. On the real grippers (arms still), each one closes
on a held bottle, keeps about the set force, and lets go at the end.

### 5. Anchor the replay to the bottle, not to where the hands start (computer)

**Why.** The bottle on the table has to be where the recorded grippers closed on it.

**What.**
- From the recording, find **where the bottle was**: the left gripper's fingertip position while it holds the bottle
  (3–14 s), using steps 1–2.
- Add a replay mode in which the whole recorded scene is placed so that this point lands on the **real bottle's
  position**, measured in the robot's frame (x forward, y left, z up from the robot base). Turning the scene about the
  vertical axis is allowed; tilting it is not.
- Before the replay starts, the arms move slowly (0.1 m/s) to the first recorded pose, gripper direction included.
  Then the replay runs.

**Done when.** The planned path, drawn as numbers or a small plot, shows both grippers arriving at the bottle position
at the recorded gripping times.

### 6. Choose the table, bottle and robot height, and check the reach (tape measure + computer)

**Why.** The free-air replay showed the right hand **stops short at its highest reaches** (up to 6 cm) because of a
joint limit. With a table, a hand that can't reach means a missed grasp.

**What.**
- Measure the table height and choose where the bottle stands (for example 35–45 cm in front of the robot, between the
  arms). Use an **empty plastic bottle with a loosened cap** first.
- Check every planned pose against the arms' reach and joint limits. This is a computer check of deploy's own arm
  model, so nothing moves.
- Move the table or the bottle, use `--scale` below 1, or change the lift height, until every pose is reachable with
  margin. The lift sits at 0.422 m, and deploy only accepts `--lift` targets up to 0.400 m.
- Add a **table guard** to the replay: refuse any fingertip target lower than the table top plus a margin (for example
  3 cm), except at the bottle itself.

**Done when.** The check reports every pose reachable, no target inside the table, and both grasp points on the bottle.

### 7. Rehearse without the bottle (robot, supervised)

**What.** Same replay with the table in place but **no bottle**, arms + grippers, grip mode on. Then a short part
(e.g. 3–14 s) with the bottle on the table but the replay **stopped before the fingers close** (`--duration`).

**Done when.** The grippers arrive around the empty bottle position at the right times, point the right way, and no
hand comes closer than the guard to the table.

### 8. First contact: hold the bottle (robot, supervised)

**What.** Replay only the "pick up and hold" part, recording 3–7 s: the left gripper closes on the bottle, and the
right gripper approaches but doesn't twist.

**Done when.** The left gripper holds the bottle at the set force for the whole part, with no fault. Measured forces are
in the log.

### 9. Twist the cap (robot, supervised)

**What.** Replay recording 3–15 s (hold + twist open) with the loosened cap, then 3–23 s (twist, set cap down).

Expect this to be the hardest part. Open loop, the cap only turns if:
- the right fingers sit on the cap within a few millimetres;
- the squeeze is enough to stop slipping but not enough to crush the bottle;
- the wrist and shear turns are big enough.

The driver caps finger speed at 30°/s, and the recorded twist is faster, so the twist may come out smaller than the
person's.

**Done when.** The loosened cap turns at least once without dropping the bottle.

### 10. The full open-and-close (robot, supervised)

**What.** The whole recording (10.8 min) with the bottle, then with a normally closed cap.

**Done when.** The cap comes off, is set down, and goes back on, with no fault. If it repeatedly fails at the same
moment, that moment shows what an open-loop replay can't do. The next stage would then be closed-loop control: using
the gripper cameras and forces while moving, as the original UMI policy does.

---

## Rules that stay in force

- **Start `replay_umi.py run` before the robot session**, never during one. Never start big programs (numpy, scipy,
  tests) while a session runs.
- Run `maver-mac preflight` before every session. Use the read-only `monitor` to check for latched stops.
- One new kind of motion at a time, each approved by the supervisor, with a hand on the physical E-stop. Verify how the physical E-stop affects your grippers before testing. A gripper fault drops whatever it holds.
- deploy (`hexfellow-deploy-106`) and the gripper driver are never edited. All changes go in maver-mac.
