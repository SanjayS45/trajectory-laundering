# Hexfellow bottle cap from UMI demonstrations: report

**EECS/ME C106A Final Project · Sanjay Sundaram, Maxwell Armstrong, Kenny Lineker**
Industry track: Gradient Robotics × Haoru (Sastry Group), Project 3, "Kinematics filtering
and retargeting for a UMI dataset". Status as of 2026-12-09.

This report has two parts. **Part A** is the task: a Hexfellow Maver X4 unscrewing (and
rescrewing) a water-bottle cap with two arms, from the team's UMI demonstrations, in sim and
on the real robot. **Part B** is the data-cleaning study the project brief asked for: gates,
repair and retargeting for UMI-style demos, tested on synthetic cap-unscrew demos with
labelled faults and on real GenRobot recordings.

Every number below is quoted from a file in this repo, named next to it. Where a result
does not exist yet it says **TODO**.

---

# Part A: the bottle task

## A1. The task

The robot stands at a table with a water bottle on it. The **left arm's UMI gripper holds the
bottle body; the right arm's UMI gripper twists the cap off**, then screws it back on. The
split comes from the demonstrations themselves. In UMI005 session 2 ("Open bottles"), the
recorded fingertip forces show (`robot/to_do_list_2.md`):

| Recording time | Left gripper (003L) | Right gripper (003R) |
|---|---|---|
| 3–14 s | holds the bottle (up to 7.9 N) | twists the cap open (7–15 s, up to 12.8 N) |
| 16–23 s | short touches (cap down, bottle down) | short touches |
| 27–35 s | holds (up to 5 N) | — |
| 42–61 s | holds the bottle (up to 7.7 N) | twists the cap closed (50–59 s, up to 7.2 N) |

The bottle is a 16 oz bottle: 182 mm tall, 66 mm body, 37 mm neck, 39 × 15 mm cap
(`trajlaunder/bottle.py`, from Maxwell's measurement in
`bottle-replay/outputs/HexFellow wrist replay/placement.json`).

## A2. How it maps to the course rubric

| Requirement | What we use |
|---|---|
| **Sensing** | Demo side: UMI wrist cameras, controller tracking, jaw encoders and four fingertip load cells per recording; the forces label which hand holds and which twists. Robot side: ZED head camera and a single table ArUco marker → table/bottle frame (`bottle-replay/work/umi-demo/table_tag.py`; in our sim, `trajlaunder/perception.py`: ArUco → bottle pose, depth → cap height); joint feedback; gripper load cells for grip mode (to be calibrated). |
| **Planning** | Recording filter (withhold or repair pose samples), per-clip IK feasibility on both seven-joint arms, retiming to arm and jaw speed limits, bottle-anchored retargeting (place each hand's recorded contact on the real contact point, yaw only; `robot/maver-mac/src/maver_mac/anchor.py`), reach and collision checks on the deploy model (`trajlaunder/hexreach.py`), two-hand unscrew planning that ratchets the cap within the ±45° last-wrist-joint limit (`trajlaunder/bottle_task.py`). |
| **Actuation** | The deploy stack, unmodified: Pink QP IK → MIT joint servo, on the MuJoCo plant in sim and on the real arms through `maver-mac`; UMI grippers (two Feetech STS3250 servos per hand) through the UMI gripper driver, with grip mode (force-limited squeeze, default 8 N) for holding. |
| **Hardware** | Hexfellow Maver X4 (two Archer X7 arms, Theta lift, swerve base), UMI grippers 003L/003R mounted on the wrists, ZED head camera, a real bottle on a table. Driven from an Apple Silicon Mac over Ethernet. |

## A3. Results so far: sim and replay (`bottle-replay/`)

### Recording filter over the whole class cohort

From `bottle-replay/outputs/full-cohort/README.md`:

- **1,049 of 1,051 recordings filtered** (21.7 h); all 1,049 passed the export check; 2 failed
  on input (chunks with no tracking poses).
- Hand-position samples: **97.17% kept**, 32 interpolated, **2.83% withheld** for review
  (13,637,985 / 32 / 397,193). Withheld share per recording: median 0.027%, 90th percentile
  5.29%.
- Quality tiers: 424 clean, 387 minor, 173 moderate, 60 heavy, 5 all withheld, 2 failed. All
  five all-withheld recordings start between 08:24 and 08:27 UTC on 11/22 on three devices,
  which points to a tracking outage rather than the filter.
- Task from narration: 615 bottle candidates, 430 unclear, 4 other. **Bottle source-quality
  shortlist: 505** (bottle candidate, clean or minor tier, joined sensor timeline).
- Most withheld time comes from freezes followed by a jump (2,491 s) and long constant-position
  stretches (1,603 s). Sudden position steps are the most frequent event (16,958), but each
  covers one or two samples.
- **Repair validation**: 754 injected spikes and freezes; 670 repaired, 84 withheld, 0 missed;
  the worst accepted repair was 1.25 mm from the hidden measurement.

### Can the Hexfellow reproduce a recording?

- **998 recordings contain a verified reachable clip**, 44 need review and 9 have no consecutive
  accepted paired positions. Of the 998, 937 have a verified interval of at least 0.5 s and 318
  have one of at least 1 s.
- Whole paths: 417 recordings had aligned inputs for the complete-path screen. At the standard
  placement, 3 passed every paired waypoint and 414 needed a change.
- A passing clip is a kinematics result only. It does not establish table clearance, grasp
  success or hardware readiness (`bottle-replay/work/umi-demo/RETARGETING.md`).

### UMI006 bottle replay on the Hexfellow with mounted UMI grippers

From `bottle-replay/outputs/UMI mounted demo/README.md`. The setup is the 71.02 s recording
`UMI006_20261121T191133Z`, two seven-joint arms with Hunter's two-actuator UMI tool on each
wrist, a free-standing bottle, and MuJoCo dynamics.

| Check | Result |
|---|---|
| Table marker in rendered head image | 4.31 mm position error and 0.26° orientation error against the known sim pose |
| Wrist IK over the recording | all 1,777 paired targets within 1.31 mm and 1.19° |
| Timing | At original speed, 4 intervals exceeded the speed bounds and 17 poses exceeded the acceleration screen. Local retiming extended the replay to 73.22 s, after which every check passed. |
| Dynamic tracking | 95th-percentile position error 13.35 mm left, 5.87 mm right; 194 waypoints exceeded 10 mm or 8° on a wrist |
| Collisions | no arm/table or cross-tool collision flags on the nominal fixture |
| Task outcome | The left tool contacts the bottle at 4.72 s and lifts it about 70 mm. The right tool contacts the cap intermittently from 9.24 s. **The bottle tips past 45° at 30.67 s on set-down and ends on its side.** |

Across 11 placements of the bottle, the tip time ranged from 4.92 to 68.54 s, and all eleven
runs ended with the bottle on its side. A clearance rehearsal with the bottle parked out of the
way (half speed) passed the motion checks on all 1,777 waypoints. Its largest wrist errors were
7.51 mm left and 7.64 mm right.

**Table height** (`bottle-replay/outputs/Table height sensitivity/README.md`): lowering the
table by 0–30 mm cut the right-gripper/table contact intervals from 33 to 9 and delayed the
first tilt past 45° from 24.67 s to about 65–66 s. No run released the cap, and at 5 mm lower
the right hand missed the cap.

### Threaded detachable cap

The detachable cap rises on a passive screw guide as it turns counterclockwise and comes free
after a set number of turns. The defaults (one turn, 3 mm lead) are simulation assumptions.

| Run | Thread | Result | Source |
|---|---|---|---|
| **Scripted cap removal** (two UMI grippers, four counterclockwise wrist strokes, left gripper holds a free bottle) | 1 turn, 3 mm | **Cap released at 15.28 s and lifted 41.3 mm above the mouth, both right pads on the cap; max bottle tilt 1.69°** | `bottle-replay/outputs/Cap removal/result.json` |
| Recorded UMI006 replay | 1 turn, 3 mm | Not released; at most 0.70 turns loosened; bottle ends on its side (max tilt 95.3°) | `Cap removal/Recorded replay/feasibility.json` |
| Recorded UMI006 replay | 0.5 turn, 3 mm | Released at recording time 11.84 s; bottle ends on its side (max tilt 94.8°) | `Cap removal/Recorded half-turn/feasibility.json` |

In short, a scripted grasp-and-ratchet removes the cap in sim. The raw recorded motion,
replayed open loop, loosens the cap but tips the bottle over.

### Driver bridge rehearsal (software only)

From `bottle-replay/outputs/UMI driver bridge/README.md`: two rehearsals completed the full
71.39 s replay on Zi's controller with Raj's simulated gripper boards, with 0 physical devices
opened. Of 1,777 waypoints, 174 had a jaw target the driver would limit, and 559 of 1,776
intervals exceeded the default 30°/s finger speed on at least one hand.

## A4. Results so far: real robot (`robot/`)

- **Deploy stack on macOS.** `maver-mac` runs deploy's own control and backend processes
  unchanged. It swaps only the Linux-only pieces (inter-process semaphores, the camera-SDK
  check, the 3D window). Deploy's watchdogs, limits and SDK pin stay in force
  (`robot/maver-mac/README.md`).
- **Free-air replay on 12/8.** UMI005 session 2 replayed on the real robot, open loop and 10×
  slower than recorded: **arms for the full 10.8 min, arms + grippers for the first 3 min, no
  fault, arms within about 1–2 cm of the recorded motion, grippers within about 1° (opening)**.
  Replay speed was capped at 0.15 m/s (`robot/to_do_list_2.md`).
- **What the free-air replay showed is still missing** for a real bottle:
  - The grippers point in the robot's resting direction rather than the person's.
  - The replay is placed relative to where the hands start, not relative to the bottle.
  - The grippers can't hold anything yet. A blocked finger trips a driver stop in about 0.5 s
    unless grip mode is on, and grip mode needs calibrated load cells.
  - The robot has no model of the table.
  - Deploy's TCP is set for the GP80 gripper, not the UMI gripper.
  - The right hand also stopped up to 6 cm short at its highest reaches, on a joint limit.
- **Bottle-anchored retargeting (in progress).** `anchor.py` maps recorded controller poses to
  pad poses using the handheld rig's geometry. It then shifts each hand so that its recorded pad
  centre, averaged over its contact window, lands on the real contact: right pads on the cap
  centre, left pads on the bottle axis at holding height. Both hands share one yaw and the scene
  is never tilted. Every target is checked on deploy's arm model. The pad position on the rig is
  poorly determined (the wrist turned only about 2.5° rms during the twist). Anchoring each hand
  on its own contact means that error only bends the free-air approach, not the contacts.
- **No real bottle has been touched yet.**

## A5. Results: sim cap task through the deploy stack (`results/bottle_task/`)

**TODO: pending.** `run_bottle_task.py` plans and executes the two-hand unscrew in
`trajlaunder/hexsim.py` (Pink IK → MIT joint servo → MuJoCo, bottle + threaded cap). It takes
the bottle pose from the head camera (`perception.py`) and runs reach and collision checks
(`hexreach.py`). Results (cap release, turns, bottle tilt, tracking, collisions) will be written
to `results/bottle_task/` and summarized here once the run exists.

The earlier perception study ran on the previous tabletop-marker scene
(`results/perception/eval.json`: 60 samples, rendered head camera with ZED-like noise). Marker
pose with known table height had 0 failures, with mean 1.49 mm and p95 4.02 mm position error
and p95 2.05° yaw error. It is sensitive to the camera extrinsic: ±1° of camera pitch raised the
mean error to 13.6–15.1 mm, and using the hardware calibration file instead of the CAD extrinsic
gave a mean of 22.9 mm. It has not yet been re-run on the bottle scene.

---

# Part B: the data-cleaning study

The project brief asks for a pipeline that turns noisy UMI demonstrations into robot-executable
trajectories, fixes what can be fixed, and says why the rest is rejected. `trajlaunder/` does
this. Its synthetic demos are now cap-unscrew demonstrations. The right hand hovers, descends,
closes on the cap, twists, releases, turns back, regrips, twists again and lifts, and each twist
climbs the thread lead. Before the pivot the demos were Jenga block pushes.

## B1. Pipeline

| Stage | Module | What it does |
|---|---|---|
| 0 Ingest | `episode.py`, `genrobot.py` | Canonical episode record; resample to a uniform clock; frame changes; real MCAP loader |
| 1 Gate | `gates.py` | 14 gates: causality, SE(3) continuity, jerk, SPARC, speed, gripper validity |
| 2 Repair | `repair.py` | Despike, zero-lag SE(3) RTS smoothing, gap fill/split, time-optimal retiming |
| 3 Retarget | `retarget.py` | Task-frame anchoring, IK branch search, tool-roll relaxation, joint retiming |
| 4 Emit | `pipeline.py` | ACCEPT / REPAIRED / REJECT with reason codes and a Parquet manifest row |

Design choices worth keeping:

- **Repair vs split vs reject**, logged per episode. Short gaps are bridged. Long gaps split the
  episode into two valid fragments instead of fabricating motion.
- **SE(3)-aware smoothing**: an RTS smoother on the manifold. It is zero phase and never filters
  quaternion components independently.
- **Path and timing are different objects.** Much "jerky" data is a good path at an untrackable
  speed. Retiming to the robot's limits keeps the shape and recovers the episode.
- **Branch continuity** in IK, plus a joint-space post-check, because Cartesian smoothness does
  not imply joint smoothness near singularities.
- **Reason codes are a deliverable.** The rejection histogram says what is going wrong upstream
  (SLAM relocalization, gripper calibration, clock), not just what passed.

The same ideas run at cohort scale in Maxwell's filter (`bottle-replay/work/bottle-quality/`).
It withholds rather than invents, repairs only short, well-supported gaps, and keeps every
decision in an audit with timestamps for video lookup (Part A3).

## B2. Cleaning a synthetic corpus

`run_pipeline.py --n 240` generates a corpus at a realistic fault mix (about 35% clean, the
rest carrying one or two faults) and runs Stages 0–4. It writes:

- `results/cleaned_dataset/*.npz`: Cartesian and joint trajectories, retimed clock, provenance.
- `results/manifest.parquet`: every gate scalar and reason code for every input episode.
- `results/corpus_report.txt`: buckets, rejection and repair histograms, reject decision vs
  ground truth, throughput.

The corpus is being regenerated from cap-unscrew demos, so **read the current numbers from
`results/corpus_report.txt`**. On the earlier block-push corpus, every unrecoverable episode was
rejected and nothing recoverable was (precision and recall 1.000 on 240 episodes). The
regenerated report will show whether that holds on cap demos.

## B3. Gate validation against ground truth

Every synthetic fault is labelled, so gate accuracy is measured rather than asserted. The fault
classes are:

- PASS: clean.
- REPAIR: SLAM jump, spike, tremor, short dropout, gripper NaN, over-speed.
- FATAL: SLAM drift, long dropout, non-monotonic time, acausal gripper, gripper out of range.
- Caught at Stage 3: out of reach.

On the block-push demos, two independent seed sets × 60 seeds per class classified 1,560
episodes with zero errors. A double-fault sweep (acausal gripper combined with each of the other
11 faults, 30 seeds each) was FATAL 30/30 for each combination. These sweeps still need to be
re-run on the cap demos. The cap twist adds a slow rotation about the tool axis that the
continuity and causality gates have not seen in synthetic data.

## B4. Design bugs the ground truth caught

Each of these was invisible until a labelled fault was misclassified. That is the argument for a
labelled synthetic generator over tuning thresholds on unlabelled real data.

1. **Over-speed rejected as unfixable.** The continuity gate conflated sustained over-speed
   (fixable by retiming) with a tracking jump. Fix: score each step as a velocity against a
   local robust scale.
2. **SLAM jumps and drift were indistinguishable.** Fix: compare net to total displacement over
   the outlier steps. A jump snaps back; a drift leaves an offset.
3. **A global noise scale misread phase changes**, because dwells collapse the MAD. Fix: a
   rolling local scale, floored at 15% of the episode's 95th-percentile speed.
4. **The causality gate fired on other gates' faults.** Fixes: a median-filtered speed profile,
   interpolated gripper gaps, a confident-peak requirement, and no argmax on the search boundary.
5. **A sparse gripper signal made misalignment undetectable.** Two realistic grip cycles took
   detection to 100%. The cap demos have two grip/release cycles for the same reason.
6. **The retimer ignored path curvature.** Fix: a curvature ceiling v ≤ √(a·ds/φ), which forces
   v → 0 at reversals.
7. **Shared mutable metadata** in `Episode.copy()` corrupted the ground-truth labels.
8. **The causal-lag threshold sat inside its own noise** (5% false FATAL under tremor). It moved
   from 0.06 s to 0.10 s.
9. **Long gaps were rejected instead of split.** Fixed; the fragments now enter the dataset.
10. **Periodic tremor fooled the causality gate.** Fix: measure lag on a zero-phase 3 Hz
    low-pass of the motion.
11. **Timing analysis ran on sample index, not time.** Filtering across a timestamp hole hid a
    233 ms misalignment. Fix: resample to a uniform clock before filtering.
12. **The synthetic latency was modelled in samples, not seconds.** This was a flaw in the test
    data. Fixed in the generator, and double faults are now applied in physical order.

## B5. Real GenRobot recordings

The dataset named in the brief (`genrobot2025/10Kh-RealOmin-OpenData`) was publicly listed on
2026-11-23 and returned HTTP 401 by 11-26. GenRobot still publishes two ungated sets
([Gen-EgoData](https://huggingface.co/datasets/genrobot2025/Gen-EgoData), 500 files, and
[Das_sample_mcap_data](https://huggingface.co/datasets/genrobot2025/Das_sample_mcap_data)) and a
large gated one ([Gen-HumanEgo](https://huggingface.co/datasets/genrobot2025/Gen-HumanEgo)).
`run_real.py --download N` fetches N Gen-EgoData recordings and runs each through the pipeline.

From `results/real_data_report.txt`: five recordings were processed (the DAS sample and four Ego
tasks). **All five retargeted to a fully feasible UR5 trajectory.** Three were accepted
untouched and two were repaired. The DAS sample had timestamp-rate jitter and was resampled to a
uniform clock. fold_pants had a rotation discontinuity at the start, which was trimmed.

What real data changed (each needed a fix):

| Assumed | Actual | Handling |
|---|---|---|
| 60 Hz | ~30 Hz | Resample at the native rate, capped at 60 Hz; never invent samples |
| Gripper-width channel | none | Gripper and causality gates report "not available" instead of reading 100% NaN as FATAL |
| Task frame recorded | none | Placement search, scored on the retargeter's own feasibility checks |
| Tool z = approach | DAS: x is approach | Per-rig tool-frame correction keyed on `robot_name` (inferred, not documented) |
| Clean timestamps | DAS clock jitters (23–45 ms around 33 ms) | Flagged by the timestamp-rate gate; resampling fixes it |

Real motion also forced two gate fixes:

- A smooth wrist turn on a slow demo read as a tracking break. A discontinuity must now also be
  at least 2.5× its smaller neighbour.
- A VIO start-up transient 0.1 s into a recording rejected the whole demo. An unmatched break
  within 0.5 s of either end is now trimmed instead.

The class UMI recordings (Part A3) carry jaw encoders, fingertip forces and a known task, which
GenRobot's recordings lack.

## B6. History

The Jenga version of this study (a five-condition raw/filtered/full ablation against a simulated
tower, risk ranking, and the Jenga sim on the Hexfellow) is preserved at git tag `jenga-final`.

---

# Assumptions

**Task and setup**
1. The bottle is the 16 oz UMI005/UMI006 bottle (dimensions in `trajlaunder/bottle.py`). First
   hardware tries use an empty plastic bottle with a loosened cap.
2. The left hand holds and the right hand twists, as in the recordings. The robot repeats the
   recorded motion (retargeted) rather than running a learned policy.
3. The real-robot replay uses UMI005 session 2 on grippers 003L/003R. The sim replays use UMI006
   `20261121T191133Z`. Gripper identities, mounting and calibration values apply to this robot
   only.
4. Bottle-anchored retargeting allows a yaw about vertical and per-hand shifts, never a tilt of
   the recorded scene.

**Sim**
5. The deploy stack is used unmodified (submodule pinned at `1195136`). All changes live in
   `maver-mac`, `bottle-replay/` and `trajlaunder/`.
6. Cap thread: release after one turn with a 3 mm lead (0.5 turn in one run). These are
   simulation assumptions, to be replaced with measured values.
7. The UMI gripper MuJoCo models are Hunter's. The mounting to link 7 and the encoder-to-jaw
   conversion are estimates still to confirm with Zi.
8. Tracker-to-grasp offsets for UMI006 were fitted from contact moments (median residual 7.5 mm
   in one interval, 29.3 mm in another). They are not measured fingertip positions.
9. The sim cap task (`bottle_task.py`) assumes the last wrist joint is limited to ±45°, so the
   cap is turned by ratcheting.

**Data-cleaning study**
10. The pipeline's robot model is a UR5 (`robot.py`). The Hexfellow work uses the deploy repo's
    own model instead.
11. The synthetic fault catalogue, magnitudes and frequencies are our choices (for example SLAM
    jump 5 cm / 4 frames, drift 6 cm, tremor 3.5 mm at 8–16 Hz, acausal gripper latency 233 ms).
12. Gate thresholds are calibrated on synthetic distributions and need re-calibration on real
    recordings. The causal-lag gate has a detection floor of about 100 ms.
13. The DAS rig's approach axis (body x) is inferred from the data.

# Limitations

- **No real cap has been removed.** The real robot has only replayed in free air with empty
  jaws. Grip mode, load cells, bottle anchoring, the table guard and the reach check are proposed
  or in progress; none of them is an implemented protection yet.
- **The real replay is open loop.** There is no camera or force feedback during motion, and at
  most one registration before motion. Open loop, a cap only turns if the fingers sit within a
  few millimetres of it and the squeeze is right. Repeated failure at the same moment would show
  what open-loop replay can't do; the next stage would be closed-loop control.
- **The sim cap thread is a model**: a passive screw guide with assumed turns and lead, no
  calibrated thread friction and no calibrated grip force. A sim cap release shows that the
  motion turns the cap far enough under those assumptions, not that a real cap will come off.
- **Recorded replays tip the bottle in sim.** Every UMI006 replay placement ended with the bottle
  on its side. Only the scripted removal keeps it upright.
- **The finger speed cap (30°/s)** is below the recorded twist speed, so the robot's twist may
  come out smaller than the person's.
- **Kinematic clip feasibility is not task feasibility.** The 998 reachable clips are IK results
  at one placement, not grasp or clearance results.
- **Perception accuracy is measured in sim only** and is very sensitive to the camera extrinsic
  (see A5).
- **Data-cleaning validation on cap demos is pending.** Real-data validation so far is five
  GenRobot recordings with no gripper channel and no object frame.

# Reproduce

```bash
git submodule update --init

# Part B pipeline
source env.sh
python -m pytest tests -q
python run_pipeline.py --n 240          # results/cleaned_dataset/, manifest.parquet, corpus_report.txt
python run_real.py --download 4         # results/real_data_report.txt

# Sim cap task (deploy venv; see README for setup)
PY=external/hexfellow-deploy-106/.venv/bin/python
$PY run_bottle_task.py                  # results/bottle_task/  (TODO)
$PY run_perception_eval.py
external/hexfellow-deploy-106/.venv/bin/mjpython view_bottle.py

# bottle-replay (from bottle-replay/; Hunter's meshes in $HUNTER_DIR)
./scripts/setup-simulation.sh
.venv-umi/bin/python work/umi-demo/replay.py --hunter-dir "$HUNTER_DIR" --out /tmp/umi-bottle-run
.venv-umi/bin/python work/umi-demo/cap_removal_demo.py --hunter-dir "$HUNTER_DIR" --out /tmp/umi-cap-removal
python3 work/table-contact-review/check_heights.py
.venv/bin/python work/bottle-quality/categorize_cohort.py ~/umi-all-sessions outputs/full-cohort

# Real robot (from robot/maver-mac/; supervised, E-stop in reach)
bash setup-macos.sh
.venv/bin/maver-mac sim api
.venv/bin/python scripts/replay_umi.py prepare /path/to/session --out runs/replay_prepared
.venv/bin/maver-mac preflight -i en5
# then follow robot/notes/controlling_robot_progress_dec_8.md
```
