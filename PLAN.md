# Plan: Hexfellow bottle-cap unscrew, to the demo and the website

**Team:** Sanjay Sundaram, Maxwell Armstrong, Kenny Lineker
**Track:** Industry, Gradient Robotics × Haoru (Sastry Group), Project 3
**Updated:** 2026-12-09 · **Demo:** 12/10–12/11 · **Website due:** 12/18

## Goal

The Hexfellow Maver X4 opens a real water bottle standing on a table: the left arm's UMI
gripper holds the bottle body while the right arm's UMI gripper unscrews the cap, and then
screws it back on. Motions come from the team's UMI demonstrations (UMI005 session 2, "Open
bottles"; UMI006 for the sim replays), filtered and retargeted onto the robot. The Jenga task
has been dropped; its last state is at git tag `jenga-final`.

What session 2 contains (from the recording's fingertip forces, `robot/to_do_list_2.md`): the
left gripper holds the bottle at 3–14 s (up to 7.9 N) while the right twists the cap open at
7–15 s (up to 12.8 N); the left holds again at 42–61 s (up to 7.7 N) while the right twists the
cap closed at 50–59 s (up to 7.2 N).

## Where we are (12/9)

| Done | Where |
|---|---|
| All 1,051 C106a recordings filtered; per-clip retargeting feasibility | `bottle-replay/outputs/full-cohort/` |
| UMI006 bottle replay on the Hexfellow in MuJoCo with mounted UMI grippers, through the deploy controller | `bottle-replay/outputs/UMI mounted demo/` |
| Threaded detachable cap in sim; scripted cap removal succeeds | `bottle-replay/outputs/Cap removal/` |
| Arm + gripper driver bridge rehearsal (software only, 0 devices opened) | `bottle-replay/outputs/UMI driver bridge/` |
| Deploy stack running on macOS, driving the real robot over Ethernet | `robot/maver-mac/` |
| **Free-air replay of UMI005 session 2 on the real robot (12/8)** | `robot/notes/controlling_robot_progress_dec_8.md` |
| Bottle-anchored retargeting math (handheld rig geometry, per-hand contact anchoring, reach check) | `robot/maver-mac/src/maver_mac/anchor.py` (in progress) |
| Data-cleaning pipeline, synthetic demos being converted to cap unscrews | `trajlaunder/`, `run_pipeline.py` |

## Remaining work, in order

Hardware steps follow the 10-step plan in `robot/to_do_list_2.md`; each has a "done when" there.
Every hardware step is supervised, one new kind of motion at a time, hand on the physical E-stop.

| # | Work | Done when | Owner |
|---|---|---|---|
| 1 | **Gripper direction**: controller-to-gripper mounting for each hand (rig docs, or a 3-pose calibration recording) | At the grip moments each hand's finger direction is known in degrees and matches the gripper-camera video | Maxwell |
| 2 | **UMI tip point**: measure fingertip centre vs flange; convert fingertip poses to deploy's (GP80) TCP in maver-mac | A slow 20° wrist turn keeps the fingertips within ~1 cm | Maxwell |
| 3 | **Load cells** for 003L/003R: zero and span | Open fingers read ~0 N; a known weight reads within ~0.5 N | Maxwell |
| 4 | **Grip mode** in the replay (`DriverConfig.grip`, force limit agreed with the supervisor) | Software-gripper tests pass; each real gripper holds a bottle at set force and releases | Maxwell |
| 5 | **Anchor the replay to the bottle**, not to where the hands start (yaw allowed, no tilt; slow 0.1 m/s move to the first pose) | The planned path brings both grippers to the bottle at the recorded grip times | Maxwell |
| 6 | **Table, bottle, lift height, reach check, table guard** (empty plastic bottle, loosened cap first) | Every pose reachable with margin, no target inside the table, both grasp points on the bottle | Maxwell |
| S1 | **Sim cap task**: bottle + threaded cap scene in `hexsim.py`, head-camera bottle pose (`perception.py`), reach/collision (`hexreach.py`), two-hand plan and execution (`bottle_task.py`, `run_bottle_task.py`), results to `results/bottle_task/`, video from `view_bottle.py` | Planned unscrew releases the cap in sim through the unmodified deploy stack; numbers in `REPORT.md` | Sanjay |
| S2 | **Pipeline on cap demos**: regenerate `results/corpus_report.txt` with the cap-unscrew synthetic corpus; tests green | Report regenerated, `pytest` passes | Sanjay |
| 7 | **Rehearse without the bottle** on the robot (table in place, grip mode on); then 3–14 s with the bottle, stopped before the fingers close | Grippers arrive at the empty bottle position on time, pointing right, never closer than the guard to the table | Maxwell |
| 8 | **Hold the bottle**: replay 3–7 s; left closes, right approaches without twisting | Left holds at set force with no fault; forces logged | Maxwell |
| 9 | **Twist the cap**: 3–15 s with a loosened cap, then 3–23 s | The loosened cap turns at least once without dropping the bottle | Maxwell |
| 10 | **Full open-and-close**: whole recording with the bottle, then with a normally closed cap | Cap off, set down, back on, no fault | Maxwell |
| W | **Website** (12/12–12/18): videos, sim-vs-real comparison, results, data-cleaning study | Published by 12/18 | Sanjay (writing), all (content) |

Kenny's role in the remaining work is TBD (he did the clip review in
`bottle-replay/outputs/filtering-checkpoint/review.csv`).

Steps 7–10 depend on 1–6 being implemented and validated; none of the protections in 4–6
exist in the current replay. If 12/10 arrives before step 9, the demo falls back as below.

## What the demo will show

In order of preference, depending on how far the hardware steps get:

1. **Real bottle opened** (step 9 or 10): the robot holds a real bottle and turns the cap off,
   from the retargeted UMI demo.
2. **Real hold + sim unscrew**: the robot holds the bottle (step 8) and approaches the cap; the
   same retargeted motion unscrews the threaded cap in sim.
3. **Free-air replay + sim**: the 12/8 free-air replay of session 2 on the real robot (already
   working), side by side with the sim replay and the sim cap removal.

In every version: the data story (1,051 recordings filtered, what was withheld and why, which
clips the Hexfellow can reach), and how the left-holds/right-twists split comes from the
recorded fingertip forces.

## Risks

| Risk | Mitigation / fallback |
|---|---|
| Open-loop replay can't turn the cap: the right fingers have to sit within a few mm of the cap, squeeze enough not to slip without crushing the bottle | Loosened cap and empty plastic bottle first; bottle-anchored contacts (step 5) put each hand on its contact point; next stage would be closed-loop (gripper cameras and forces) |
| Driver caps finger speed at 30°/s, slower than the recorded twist; twist comes out smaller | Retime arms and hands together; the bench rehearsal already flags 559 of 1,776 intervals above 30°/s on at least one hand |
| Any gripper fault opens both grippers and drops what they hold | Test only where a drop is harmless; grip mode with a supervisor-agreed force limit |
| Right hand stops short at its highest reaches (up to 6 cm, joint limit) | Reach check on deploy's model (step 6); move table/bottle, `--scale` < 1, or change lift (deploy accepts `--lift` up to 0.400 m) |
| Last wrist joint limited to ±45°, so the cap can't be turned in one stroke | Ratchet: grip, twist, release, turn back, regrip (the sim planner does this) |
| Pad position on the handheld rig poorly known (wrist turned only ~2.5° rms during the twist) | Per-hand contact anchoring: a wrong pad offset bends only the free-air approach, not the contacts (`anchor.py`) |
| Table contact in sim replays, bottle tipping on set-down | Table guard; measured table registration; the sim table-height study shows the sensitivity |
| Control loop faults if heavy programs start mid-session | Start `replay_umi.py run` before the robot session; never load NumPy/SciPy during one |
| Sim cap thread model is an assumption (one turn, 3 mm lead) | Enter measured values; present sim cap removal as sim only |
| Little lab time before 12/10 | Demo ladder above; the free-air replay already works |

## Open items

- Confirm load-cell calibration procedure and grip force limit with the supervisor.
- Get the UMI rig's controller-to-gripper mounting from whoever built it (or record the calibration).
- Measured table height, bottle placement, tag pose for the lab layout.
- Group size (3 vs the required 4–5) and the use of simulation in the presentation: confirm staff approval in writing.
