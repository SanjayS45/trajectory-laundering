# Trajectory Laundering — Build Report

**EECS/ME C106A Final Project · Sanjay Sundaram, Maxwell Armstrong, Kenny Lineker**
Industry track: Gradient Robotics × Haoru (Sastry Group), Project 3
Built 2026-11-23 → 11-26, entirely in simulation (staff-approved; hardware access resumes in Berkeley).

---

## 1. What was built

A complete, tested pipeline that takes noisy UMI hand demonstrations and produces
robot-executable joint trajectories, plus a physics benchmark that measures what each
stage of the pipeline is worth, using a simulated Jenga tower as the acceptance test.

| Stage | Module | What it does |
|---|---|---|
| 0 Ingest | `episode.py` | Canonical episode record; resample to a uniform clock; frame changes |
| 1 Gate | `gates.py` | 14 gates: causality, SE(3) continuity, jerk, SPARC, speed, gripper validity |
| 2 Repair | `repair.py` | Despike, zero-lag SE(3) RTS smoothing, gap fill/split, time-optimal retiming |
| 3 Retarget | `retarget.py` | Task-frame anchoring, IK branch search, tool-roll relaxation, joint retiming |
| 4 Emit | `pipeline.py` | ACCEPT / REPAIRED / REJECT with reason codes and a manifest row |
| 5 Validate | `simulate.py` | MuJoCo replay against a free-body 36-block Jenga tower |

About 5,000 lines of Python. **Test suite: 56 tests, all passing.**

### Deliverables on disk

| Path | Contents |
|---|---|
| `PLAN.md` | Project plan and schedule |
| `trajlaunder/` | The pipeline package |
| `tests/` | Kinematics, scene-agreement, gate, repair and retargeting tests |
| `run_ablation.py` → `results/ablation_report.txt` | The five-condition Jenga benchmark |
| `run_pipeline.py` → `results/cleaned_dataset/`, `results/manifest.parquet` | **The cleaned dataset** with per-episode provenance |
| `make_media.py` → `media/*.mp4`, `results/risk_ranking.txt` | Videos and the risk-ranking experiment |
| `make_figures.py` → `media/*.png` | Charts of the benchmark |
| `run_real.py` → `results/real_data_report.txt` | Real GenRobot recordings through the full pipeline |
| `view_sim.py` | **Live 3D simulation** (`.venv/bin/mjpython view_sim.py`) |
| `env.sh` | Environment setup (`source env.sh`) |
| `results/run1_…` – `run4_…` | Superseded runs, kept for audit; each was re-run after a fix and is explained in §7 |

---

## 2. Headline result

On 78 demonstrations covering 12 fault types, replayed against a physically simulated tower:

| | Raw replay | Raw + online abort | **Full pipeline** |
|---|---|---|---|
| Tower collapses | **17 / 78 (21.8%)** | 12 / 78 (15.4%) | **0 / 78** |
| Success rate on executed demos | 67.9% | 65.4% | **100% (48 / 48)** |
| Demos with unintended arm contact | 18 | 17 | **0** |
| Median TCP tracking error | 0.70 mm | 0.74 mm | **0.09 mm** |

![Outcomes per condition](media/ablation_outcomes.png)

Three findings carry the project:

1. **The full pipeline never collapsed the tower** and succeeded on every demonstration it
   chose to execute. Raw replay collapsed it on more than one demo in five.
2. **A reactive safety layer cannot substitute for cleaning the data.** The online abort
   cut raw collapses by about 30%, not to zero, and the per-fault breakdown shows why. It
   rescued **all 5** *tremor* collapses, because tremor damage builds up over seconds and
   the monitor has time to react. It rescued **none of the 4** *SLAM-jump* collapses and
   none of the 3 timestamp-glitch collapses, because those do their damage within a frame
   or two, before any monitor can respond. (Drift: 1 of 4 rescued.) Fast faults have to be
   removed from the data before execution.
3. **Retargeting is what makes displaced demos usable.** Demos recorded against a tower
   in a different place (`out_of_reach`) miss under raw replay *and* under gate+repair
   (0 / 6 each). Only task-frame anchoring in Stage 3 recovers them (6 / 6).

---

## 3. The ablation benchmark

Every demonstration is executed under five conditions on an identical simulated tower:

| | Condition | Processing |
|---|---|---|
| A | Raw | Recorded poses → streaming IK, no checks |
| A2 | Raw + abort | As A, with the online abort layer |
| B | Filtered | Stages 1–2 (gate, repair) → streaming IK |
| C | Full | Stages 1–3 (adds anchoring, environment-aware branches, relaxation, joint retiming) |
| D | Full + abort | As C, with the online abort layer |

The corpus is **balanced**: 6 episodes of each of the 12 fault types plus 6 clean, each
aimed at a centre block the risk ranker would choose. Balance matters more than size here:
a corpus drawn at realistic fault frequencies would be dominated by common faults and say
almost nothing about the rare, dangerous ones.

**Outcomes:** *success* = target pushed ≥ 25 mm with the tower intact · *collapse* = any
other block moved > 12 mm or tilted > 12° · *safe fail* = tower intact, no extraction ·
*rejected* = the pipeline declined to execute it.

```
Outcome counts per condition (S success, X collapse, f safe-fail, - rejected)

condition        n  succ  coll  safe  rej | succ%tot coll%tot succ%exe coll%exe abort cntct tcp_mm
--------------------------------------------------------------------------------------------------
A_raw           78    53    17     8    0 |    67.9%    21.8%    67.9%    21.8%     0    18   0.70
A2_raw_abort    78    51    12    15    0 |    65.4%    15.4%    65.4%    15.4%    21    17   0.74
B_filtered      78    42     0     6   30 |    53.8%     0.0%    87.5%     0.0%     0     0   0.09
C_full          78    48     0     0   30 |    61.5%     0.0%   100.0%     0.0%     0     0   0.09
D_full_abort    78    48     0     0   30 |    61.5%     0.0%   100.0%     0.0%     1     0   0.09

Per fault type (one symbol per episode)

fault                          A_raw  A2_raw_abort    B_filtered        C_full  D_full_abort
clean                         SSSSSS        SSSSSS        SSSSSS        SSSSSS        SSSSSS
slam_jump                     XSXXXS        XSXXXS        SSSSSS        SSSSSS        SSSSSS
slam_drift                    fXXXfX        fXfXfX        ------        ------        ------
spike                         SSSSSX        SSSSSX        SSSSSS        SSSSSS        SSSSSS
tremor                        XXXSXX        fffXff        SSSSSS        SSSSSS        SSSSSS
short_dropout                 SSSSSS        SSSSSS        SSSSSS        SSSSSS        SSSSSS
long_dropout                  SSSSSS        SSSSSS        ------        ------        ------
nonmonotonic_time             SSXXSX        SSXXfX        ------        ------        ------
acausal_gripper               SSSSSS        SSSSSS        ------        ------        ------
gripper_nan                   SSSSSS        SSSSSS        SSSSSS        SSSSSS        SSSSSS
gripper_out_of_range          SSSSSS        SSSSSS        ------        ------        ------
overspeed                     SSSSSS        SSSSSS        SSSSSS        SSSSSS        SSSSSS
out_of_reach                  ffffff        ffffff        ffffff        SSSSSS        SSSSSS
```

**Reading the per-fault table.** Each symbol is one demonstration: S success,
X collapse, f safe fail, – not executed.

- **Where the danger is.** Raw collapses come from five fault types: SLAM jump, SLAM
  drift, tremor, timestamp glitches, and spikes. All five are *pose-stream* corruptions
  that make the arm lunge or vibrate near the tower. Every one of them reaches zero
  collapses under the full pipeline: jumps, spikes and tremor by *repair* (6 / 6 succeed);
  drift and timestamp glitches by *rejection*.
- **Gate + repair alone gets you to zero collapses** but leaves yield on the table: the
  6 displaced demos fail safely. Stage 3 converts those into successes, which is why C has
  the higher success count (48 vs 42) at the same zero collapses.
- **The pipeline gives up some replays that would have worked.** Raw succeeds on 53
  demos and the full pipeline on 48. The difference is demos the pipeline rejects that
  happen to replay fine as a pusher: long dropouts (salvaged as fragments for the dataset
  but not a whole demo to replay), acausal gripper streams, out-of-range gripper widths,
  and three timestamp-glitch demos that got lucky. This is the intended trade. Those
  episodes carry corrupt action labels; a policy *trained* on them learns the wrong
  mapping even though a *replay* survives. Replay success is not the only thing a dataset
  has to be good for.
- **The abort layer is nearly free on clean data:** one abort across 48 full-pipeline
  executions, and that run still succeeded. On raw data it has a real cost: on the one
  tremor demo that raw replay got right, the abort tripped mid-push and the retract itself
  disturbed the tower, turning a success into a collapse. A retract is not a free action
  when the tool is 40 mm inside a tower.
- **Over-speed never collapses the tower,** even raw. At 4.5× the TCP peaks near 1 m/s,
  still inside the arm's joint-speed limits, and the simulated contact does not penalize
  the impact. This is a limit of the simulator, not evidence that over-speed is safe
  (see §10). Retiming makes it safe by construction regardless.

![Collapses by fault type](media/ablation_by_fault.png)

**Tracking.** The full pipeline's trajectories are retimed to the arm's derated limits,
so the controller never saturates (max rate-limit lag 0.000 rad) and the TCP tracks to
0.09 mm. Raw replay saturates joint velocity in places (lag up to 0.61 rad) and tracks
8× worse.

---

## 4. Cleaning a corpus

The benchmark measures the pipeline; this run *uses* it. A 240-episode synthetic corpus
at a realistic fault mix (about 35% clean, the rest carrying one or two faults, weighted
toward SLAM jumps and over-speed) goes through Stages 0–4 and produces the cleaned dataset:
`results/cleaned_dataset/*.npz` (Cartesian trajectory, joint trajectory, retimed clock and a
provenance record per file) plus `results/manifest.parquet` (every gate scalar and reason code
for every input episode).

```
Corpus: 240 episodes, 30.9 min of demonstration
Wall time 226s on 7 workers  ->  3830 episodes/hour, 8.2 demo-hours per wall-hour

Buckets
  REPAIRED   130  (54.2%)
  ACCEPT      73  (30.4%)
  REJECT      37  (15.4%)

Rejection reasons (an episode can carry several)
  continuity_trans               13
  grip_range                      9
  timestamp_monotonic             9
  causal_lag                      8
  timestamp_gap                   1

Repairs applied to kept episodes
  despike                        43
  retime                         30
  resample_uniform_clock         22
  fill_gripper                   18
  anchor_to_task                 13
  split_on_gap                    7

Reject decision vs ground truth (unrecoverable fault present?)
  correctly rejected     37     wrongly kept        0
  wrongly rejected        0     correctly kept    203
  precision 1.000   recall 1.000

Cleaned episodes written: 210 -> results/cleaned_dataset/
```

- **85% of episodes are kept,** most of them repaired rather than accepted
  untouched. A gate-only filter (keep only what passes untouched) would have discarded
  **66%** of this corpus (158 / 240); repair and retargeting bring the
  loss down to 15%. Of the 44 episodes the gates call fatal, 7 are long
  gaps that splitting salvages.
- **The rejection histogram is the deliverable Gradient actually wants.** It says what is
  going wrong upstream: tracking discontinuities lead, then gripper-encoder range errors and
  timestamp glitches. That points at SLAM relocalization and the gripper calibration in the
  collection rig, not at the people collecting.
- **Long-gap episodes are salvaged** as two valid fragments each rather than thrown away
  whole (240 in, 203 kept, 210 files out).
- **Precision 1.000, recall 1.000.** Every episode carrying an unrecoverable fault was
  rejected, and nothing recoverable was. (`resample_uniform_clock` counts episodes whose
  input clock was irregular, mostly dropouts, now logged as a repair for provenance.) Earlier runs of this corpus reached 0.973 and then
  0.946 recall; both misses are explained in §7 (bugs 12 and 13). One was a real gate bug,
  the other a flaw in how the synthetic latency was modelled.
- **Throughput:** 15.7–22.6 demonstration-hours per wall-hour on this laptop (7 cores) in
  uncontended runs. The 8.2 shown above is from the final run, which shared the CPU with the
  live MuJoCo viewer, so it understates the pipeline's speed. At the conservative 15.7, the
  full 13,000-hour corpus would take roughly 830 laptop-hours, or about 4 days on a 64-core
  machine. That excludes download and video decode, which will dominate; the pose stream
  is a small fraction of each MCAP file, so skipping the video is the biggest speed-up.

---

## 4b. Real GenRobot recordings

**The dataset named in the brief is gone.** `genrobot2025/10Kh-RealOmin-OpenData` was
publicly listed on 2026-11-23 (its metadata read fine, 36.9 TB). By 11-26 it had been
removed from GenRobot's public listing and returns HTTP 401, which HuggingFace serves for a
private or deleted repo. Accepting terms will not bring it back. GenRobot still publishes
two **ungated** datasets that need no account:

| Dataset | Size | Contents |
|---|---|---|
| `Das_sample_mcap_data` | 40 MB | one recording from the DAS handheld capture rig |
| `Gen-EgoData` | 47.6 GB, 500 files | 4.2 h of egocentric demos with SLAM poses, ~95 MB each |
| `Gen-HumanEgo` (gated) | 62.7 TB | 1,800+ h; likely the successor to the vanished set |

`run_real.py --download N` fetches N Gen-EgoData recordings, one per task category, and runs
each through the complete pipeline. Five recordings were processed: the DAS sample and four
Ego tasks. **All five became fully feasible UR5 trajectories**; three were accepted
untouched and two repaired:

Links (public and ungated, verified 2026-11-28):
- https://huggingface.co/datasets/genrobot2025/Gen-EgoData. Recordings used:
  [fold_clothes](https://huggingface.co/datasets/genrobot2025/Gen-EgoData/tree/main/Domestic_Services/Bedroom/clothing_organization/fold_clothes),
  [fold_pants](https://huggingface.co/datasets/genrobot2025/Gen-EgoData/tree/main/Domestic_Services/Bedroom/clothing_organization/fold_pants),
  [organize_plates_and_bowls](https://huggingface.co/datasets/genrobot2025/Gen-EgoData/tree/main/Domestic_Services/Kitchen/Organization/organize_plates_and_bowls),
  [organize_utensils](https://huggingface.co/datasets/genrobot2025/Gen-EgoData/tree/main/Domestic_Services/Kitchen/Organization/organize_utensils)
- https://huggingface.co/datasets/genrobot2025/Das_sample_mcap_data
- https://huggingface.co/datasets/genrobot2025/Gen-HumanEgo (gated; the large set)

```
Real GenRobot recordings: 5

file                                     rig               sec    Hz drop  vmax    gate    bucket  retarget  cond  gate reasons -> repairs
das_sample.mcap                          data_collector   14.6  30.0    0  0.74  REPAIR  REPAIRED   OK 1.00  19.3  timestamp_rate -> resample_uniform_clock
ego_fold_clothes_0.mcap                  das_ego          29.9  30.0    0  0.50    PASS    ACCEPT   OK 1.00  19.6  - -> -
ego_fold_pants.mcap                      das_ego          30.1  30.0    0  0.29  REPAIR  REPAIRED   OK 1.00   8.3  continuity_rot -> trim_boundary
ego_organize_plates_and_bowls.mcap       das_ego          31.5  30.0    0  0.49    PASS    ACCEPT   OK 1.00  21.3  - -> -
ego_organize_utensils.mcap               das_ego          28.1  30.0    0  0.30    PASS    ACCEPT   OK 1.00   8.4  - -> -

retargeted to a fully feasible UR5 trajectory: 5/5
```

**What real data changed.** The schema differed from my synthetic assumptions in five ways,
and each needed handling (bugs 14–18 in §7):

| Assumed | Actual | Handling |
|---|---|---|
| 60 Hz | ~30 Hz (`expect_hz` 29.999) | Repair resamples at the native rate, capped at 60 Hz; never invents samples |
| Gripper-width channel | **none** | Gripper and causality gates report "not available" instead of failing as 100% NaN |
| Task frame recorded | **none** | Retargeting uses the placement search, now feasibility-aware |
| Tool z = approach | DAS: **x** is approach (z points up) | Per-rig tool-frame correction, keyed on the recorded `robot_name` |
| Clean timestamps | DAS clock jitters ±35% | Correctly flagged by the timestamp-rate gate; resampling fixes it |

**What the gates found in real data:** the DAS rig's sample clock jitters (frame intervals
23–45 ms around a 33 ms median), and one Ego recording opens with a VIO start-up transient
(a 3.2° / 5 mm jump at t = 0.10 s that never reverses), trimmed rather than rejected. No
recording dropped a frame (verified from the `sequence_num` counter).

**Caveats.** Five recordings validate the loader and show the gates behave on real motion;
they do not calibrate thresholds, which needs hundreds. The DAS tool-frame correction is
inferred from the data (the axis that points consistently forward), not from rig
documentation, and must be confirmed with GenRobot. These are not Jenga demos, so they
exercise Stages 0–3 only; there is nothing task-specific to replay in simulation.

---

## 5. Risk-ranking validation

```
Risk-ranking validation: one clean demo per candidate block, full pipeline, simulated

   block   risk    outcome  neigh_mm   tilt
  (8,1)  -1.23    success       2.8    0.2
  (7,1)  -1.14    success       2.4    0.3
  (6,1)  -1.05    success       3.9    0.4
  (5,1)  -0.95    success       2.7    0.3
  (4,1)  -0.86    success       3.8    0.3
  (3,1)  -0.77    success       4.4    0.5
  (2,1)  -0.68    success       3.4    0.3
  (8,0)   0.27   collapse      21.7   21.9
  (8,2)   0.27   collapse      20.5   21.1
  (7,0)   0.36   collapse      20.0   20.1
  (7,2)   0.36   collapse      20.3   20.6
  (6,0)   0.45   collapse      22.5   21.8
  (6,2)   0.45   collapse      20.4   19.9
  (5,0)   0.55   collapse      23.5   22.6
  (5,2)   0.55   collapse      22.0   21.5
  (4,0)   0.64   collapse      23.0   22.0
  (4,2)   0.64   collapse      24.5   23.6
  (3,0)   0.73   collapse      24.6   22.8
  (3,2)   0.73   collapse      24.5   23.0
  (2,0)   0.82   collapse      24.9   23.6
  (2,2)   0.82   collapse      23.5   22.3

centre (slot 1)    success 7/7   collapse 0/7
edge (slots 0,2)   success 0/14   collapse 14/14
```

A clean demonstration on **every** candidate block (layers 2–8, all three slots), through
the full pipeline, in sim. The result is stark: **centre blocks succeed 7 / 7, edge blocks
collapse the tower 14 / 14.** An edge block pushed 42 mm out takes one side of the
crosswise layer above with it (20–25 mm of neighbour motion, 20–24° of tilt), whereas a
centre block leaves both outer blocks supporting that layer.

**This experiment corrected the ranker.** Its first version weighted the centre-slot
bonus (−0.35) below the height term's range, so it ranked high *edge* blocks such as (8,0)
above low *centre* blocks such as (4,1) — exactly backwards from what the physics shows.
With the slot term made dominant (−1.5), the ranking now separates outcomes perfectly:
every block it ranks safe succeeded and every block it ranks risky collapsed.

**Caveat.** 14 / 14 is cleaner than a real tower will be. Simulated blocks are perfectly
flat and identical, so load always splits the same way. Real Jenga blocks vary in height by
fractions of a millimetre, which is why players test for loose blocks, and on a real tower
some edge blocks are loose and safe. On hardware, the ranker should be combined with the
probing behaviour (the tentative 12 mm nudge in each demo) and the abort layer rather than
trusted alone.

---

## 6. Gate validation against ground truth

Because every synthetic fault is labelled, gate accuracy is measured, not asserted. Final
code, **two independent seed sets × 60 seeds per class** on varied target blocks:

| Fault | Expected verdict | Seed set 1 | Seed set 2 |
|---|---|---|---|
| clean | PASS | 60/60 | 60/60 |
| slam_jump, spike, tremor, short_dropout, gripper_nan, overspeed | REPAIR | 60/60 each | 60/60 each |
| slam_drift, long_dropout, nonmonotonic_time, acausal_gripper, gripper_out_of_range | FATAL | 60/60 each | 60/60 each |
| out_of_reach | PASS (caught at Stage 3) | 60/60 | 60/60 |

**1,560 classified episodes, zero errors.** Repair then restores every repairable class to
a passing episode (10/10 per class, and 4/class in the test suite).

**Double faults.** Real corpora carry several faults at once, and single-fault sweeps never
test how they interact. The stream-misalignment fault, the hardest to detect, was swept in
combination with each of the other 11 fault types (30 seeds each, applied in physical order:
the operator's motion first, then the recording pipeline's corruption):

| acausal gripper + … | FATAL |
|---|---|
| slam jump, slam drift, spike, tremor, short dropout, long dropout, nonmonotonic time, gripper nan, gripper out of range, overspeed, out of reach | **30/30 each** |

This sweep found two bugs (12 and 13 below) that every single-fault sweep had missed.

The second seed set matters. Earlier sweeps reported 100%, and a fresh set still found
tremor at 58/60. That is how bug 11 below surfaced: a validation that only ever reuses its
own seeds eventually measures how well the thresholds fit those seeds.

---

## 7. Design bugs the ground truth caught

Each of these was invisible until a labelled fault was misclassified. They are the
strongest argument for building the synthetic generator with labels instead of tuning
thresholds against unlabelled real data.

1. **Over-speed was rejected as unfixable.** The continuity gate conflated *sustained*
   over-speed (fixable by retiming) with *discontinuity* (a tracking jump). Fix: score each
   step as a velocity against a local robust scale, not as a displacement against an
   absolute bound.
2. **SLAM jumps and SLAM drift were indistinguishable.** Fix: over the outlier steps,
   compare net to total displacement. A jump snaps back, so its two displacements cancel;
   a drift leaves one unmatched offset. I had also mislabelled the taxonomy: brief jumps
   *are* repairable, only permanent drift is not.
3. **A single global noise scale misread phase changes.** Dwell phases have ~zero step
   size, which collapsed the global MAD and made ordinary motion look like a 50σ outlier.
   Fix: a rolling local scale, floored at 15% of the episode's own 95th-percentile speed.
4. **The causality gate fired on other gates' faults.** Position corruption dragged the
   cross-correlation peak to meaningless lags. Fixes: median-filter the speed profile,
   interpolate (not median-fill) missing gripper samples, require a confident peak, and
   refuse an argmax on the search boundary.
5. **A sparse gripper signal made misalignment undetectable** (0/25 caught). The demo had a
   single open/close pair. Two realistic probe cycles took detection to 100%.
6. **The retimer ignored path curvature,** sailing through push/withdraw reversals at
   cruise speed. Fix: a curvature ceiling v ≤ √(a·ds/φ), which forces v → 0 at a reversal.
7. **Shared mutable metadata.** `Episode.copy()` shared the fault-label list, so injecting
   into a copy silently corrupted the original's ground truth.
8. **The causal-lag threshold sat inside its own noise.** At 0.06 s, a fresh seed set
   showed a 5% false-FATAL rate under tremor (the peak wanders up to 4 frames). Moved to
   0.10 s, which sits in the measured gap between noise and real misalignment.
9. **Long gaps were rejected instead of split.** The plan called for salvaging both sides
   of a gap; the code threw the whole episode away. Fixed: a long gap alone now routes to
   splitting, and the fragments enter the dataset.
10. **The risk ranker was backwards for high edge blocks** (see §5).
11. **Periodic disturbance fooled the causality gate with high confidence.** Tremor puts a
    periodic component in the speed profile, so the cross-correlation has peaks at several
    lags, and one beat the true zero-lag peak — reporting 0.17–0.25 s misalignments that no
    threshold could separate from the real 0.233 s one. Fix: measure lag on a *zero-phase*
    (forward-backward) 3 Hz low-pass of the motion. It removes the 8–16 Hz tremor and keeps
    the < 3 Hz motion and gripper events, and because it is zero-phase it cannot shift the
    timing the gate is measuring.
12. **Timing analysis ran on sample index, not real time.** On an episode with both a
    long dropout and a stream misalignment, filtering straight across the 0.75 s timestamp
    hole smeared the motion profile; the 233 ms misalignment read as 67 ms, passed, and the
    episode was then *salvaged into the clean dataset* by splitting. Introduced by fix 11
    and caught only by the double-fault corpus run. Fix: resample both channels onto a
    uniform clock before any filtering.
13. **The synthetic latency was modelled in samples, not seconds.** Shifting the gripper
    a fixed 14 samples meant that on a time-compressed (fast) demo the "latency" shrank to
    52 ms, below the gate's detection floor. A real pipeline latency is a fixed time
    delay. Fixed in the generator (shift is now 233 ms at the episode's own rate), and
    double faults are applied in physical order. This was a flaw in the *test data*, not
    the gate, and it is why §4's first corpus runs reported a recall below 1.

### Bugs found by real data (§4b)

14. **The placement search ignored feasibility.** It minimized IK residual only, so it chose
    placements where IK converged with the forearm through the floor, which the retargeter
    then rejected. Synthetic demos always carried a task frame, so this fallback had never
    run. Fix: score placements on the same checks the retargeter enforces.
15. **Rig tool-frame conventions differ.** The DAS rig records a gravity-aligned IMU frame
    whose *z* points up; the pipeline asked the arm to push upward for the whole demo, and no
    waypoint was reachable. Fix: a per-rig correction (inferred; see caveats).
16. **An absent channel was scored as a broken one.** Real recordings have no gripper
    stream, and the gates read that as 100% NaN, which is FATAL. Fix: mark the channel
    absent and report its gates as "not available".
17. **A smooth wrist turn read as a tracking break.** On a slow demo the local scale shrank
    until a 1.6°/frame rotation beside 1.5°/frame neighbours scored 12.5σ. Fix: a
    discontinuity must also be ≥ 2.5× its smaller neighbour, which a ramp never is and a
    teleport always is. All 13 synthetic classes stayed at 60/60 on both seed sets.
18. **A VIO start-up transient rejected a whole recording.** A single unreversed jump
    0.1 s into a 30 s demo looked like drift. Fix: an unmatched break within 0.5 s of
    either end is trimmed, not rejected.

## 8. Physical-modelling bugs the simulator caught

1. **Wrong tool axis.** The ROS-industrial `ee_link` points *x* out of the flange; every
   approach convention uses *z*. The arm was pushing with the side of its flange.
2. **Pushing toward the robot.** Even layers were pushed back toward the base, which needs
   the arm to reach around the tower; with no obstacle model, IK went through it.
3. **IK branches through the floor.** The solver had no environment model and chose
   branches with the wrist below the table. Fix: per-link floor and obstacle clearance at
   each link's real radius, plus elbow-up branch preference.
4. **IK seeding.** A frontal pose with 34 valid solutions was missed by all five
   hand-picked seeds. Fix: deterministic random restarts, distinct-branch collection, and
   fallback to the next branch if one fails mid-trajectory.
5. **Low frontal pushes are physically infeasible** with the arm and tower on one surface.
   Fix: a 10 cm riser under the tower. Recommended for the hardware setup too.
6. **1.5 mm pusher clearance vs ~5 mm tracking error.** A PD servo without feedforward lags
   every ramp. Velocity feedforward cut TCP error from ~5 mm to ~0.1 mm (UR5-class), and a
   4.5 mm pusher gives 3 mm clearance. Unintended contacts went from hundreds to zero.

---

## 9. Assumptions (all of them)

You asked for every assumption to be listed. These are the calls made without you; each
is a place where the real system may differ.

**Robot and tool**
1. **UR5 kinematics stand in for the Hexfellow.** No Hexfellow URDF was available. The arm
   is one tuple of links in `robot.py`; swap it and everything (FK, Jacobian, IK, collision
   model, MuJoCo scene) regenerates. The Hexfellow is a bimanual *mobile* manipulator; we
   model one fixed-base arm.
2. Joint limits are tightened from the UR5's ±2π to ±π (shoulder lift [−π, 0], elbow
   ±2.7 rad) to suppress wrist flips and branch-hopping.
3. Speed limits are UR5e datasheet values; acceleration 5 rad/s². Joint retiming derates
   both to 0.5×. Cartesian retiming caps the TCP at 0.35 m/s and 1.5 m/s².
4. **The UMI gripper is modelled as a 12 cm pusher finger** of 4.5 mm radius. The gripper
   width channel is gated and repaired as data but is not actuated in sim.
5. The arm is gravity-compensated and driven by stiff joint position servos (kp 15000) with
   velocity feedforward and per-joint velocity saturation, as an industrial controller is.

**Data**
6. **The benchmark and corpus run use synthetic demonstrations**; five real GenRobot
   recordings validate the loader and Stages 0–3 (§4b). Synthetic data is the only source
   with ground-truth fault labels and with Jenga-specific demos.
7. Demos are 60 Hz, two-probe partial extractions (nudge 12 mm, withdraw, commit to 42 mm),
   min-jerk between waypoints, with 0.4 mm of hand tremor.
8. The fault catalogue, magnitudes and frequencies are my choices: SLAM jump 5 cm / 4
   frames; drift 6 cm; spike 3 cm; tremor 3.5 mm at 8–16 Hz; short/long dropout 6/45
   frames; over-speed 4.5×; acausal gripper latency 233 ms (a time delay, converted at
   the episode's own sample rate); out-of-reach (0.9, 0.5, 0.1) m. When an episode carries
   two faults, motion faults (over-speed, tremor, out-of-reach) are applied before
   recording faults, since the operator moves first and the recorder corrupts afterwards.
9. **Demos record the task frame** (`meta["T_task"]`, the tower pose), as an AR tag or
   object tracker on a real UMI rig would. Out-of-reach repair depends on this.

**Scene**
10. Standard Jenga blocks (75 × 25 × 15 mm, 600 kg/m³, μ = 0.4); **12 layers, not 18**.
11. Tower at (0.62, 0) m on a 10 × 10 cm footprint, **10 cm riser**.
12. MuJoCo 4.0.1, 2 ms step, implicit-fast integrator, elliptic cone, impratio 10. The tower
    is verified to drift < 1 mm in 3 s at rest.
13. Arm self-collision is checked kinematically in the retargeter, not simulated.
14. **Sensing is idealized.** Block poses come from the simulator state. On hardware this is
    the camera's job (AR tags / RealSense), with real noise.

**Task and scoring**
15. **The task is partial extraction** (a 42 mm push), the initial objective in the original
    Jenga proposal. Full extraction and placing on top are not attempted.
16. Success = target ≥ 25 mm along its push axis with no collapse. Collapse = any other block
    > 12 mm displaced or > 12° tilted.
17. Benchmark targets are centre blocks of layers 3–8, the ranker's preferred picks.
18. The raw baseline gets the same first-waypoint branch selection as the full pipeline, so
    the benchmark measures the stages and not a bad initial seed.
19. Abort thresholds: 0.06 rad joint tracking error (contact-force proxy, since the arm has
    no torque sensing) or 6 mm of neighbour-block motion (a stand-in for the camera).

**Thresholds**
20. **Every gate threshold is calibrated on synthetic distributions** and must be
    re-calibrated on real GenRobot shards. Values and rationale are in `gates.Thresholds`.
21. The causal-lag gate has a **~100 ms detection floor**: smaller misalignments sit inside
    the estimator's noise under heavy tremor.
22. The risk ranker is a hand-designed interpretable heuristic, not learned.

**Real data**
23. **The DAS rig's approach axis is its body x-axis**, inferred because x points
    consistently forward (0.99) while z points straight up (0.99) through the whole demo.
    The Ego rig's z already points forward and is used as-is. Confirm both against
    GenRobot's rig calibration before trusting a real-data retarget on hardware.
24. Real recordings are retargeted into an open workspace (floor only), since they are not
    Jenga tasks.

---

## 10. Limitations: what simulation does *not* tell you

- **Contact is plausible, not calibrated.** MuJoCo box-stack friction is not fitted to real
  wood. Collapse rates are **relative** comparisons between conditions on one identical
  simulated tower, not predictions of hardware success. Sim validates the *trajectory*; the
  real tower validates the *task*.
- **Over-speed looks harmless in sim** because the impact velocity it produces (≈1 m/s)
  is within the arm's limits and the contact model doesn't penalize it. A real 17 g block
  struck at 1 m/s is a different matter. Retiming makes this safe by construction; the sim
  just can't show why it matters.
- **Faults that poison learning but not replay.** Acausal gripper streams and out-of-range
  gripper widths execute fine as a pusher replay, and raw succeeds on them. They are rejected
  because they corrupt the *dataset*: a policy trained on misaligned action labels learns the
  wrong mapping. Replay success is not the only metric that matters.
- **The causal gate cannot see misalignments below ~100 ms.** Its estimator's noise floor
  under heavy tremor is about ±4 frames. Real UMI rigs target millisecond alignment, so a
  sub-100 ms offset would pass undetected.
- **Edge-vs-centre results are idealized** by perfectly uniform simulated blocks (§5).
- **Real data has been tested at small scale only:** five recordings, no gripper channel,
  no object frame. The gate thresholds are still calibrated on synthetic distributions.
- **The DAS tool-frame correction is inferred,** not documented (assumption 23).

---

## 11. What needs you

1. **Data at scale.** The original 10Kh dataset is no longer public (§4b). The ungated
   `Gen-EgoData` (500 recordings) can be pulled now with `run_real.py --download N` and
   needs no account; use it to re-calibrate the gate thresholds on real distributions. For
   more, `Gen-HumanEgo` (1,800+ h) is gated: accept its terms on HuggingFace and run
   `huggingface-cli login`. Also ask GenRobot for the rig calibration to confirm the DAS
   tool-frame correction (assumption 23).
2. **Hexfellow URDF** from Haoru / Gradient. Replace `UR5_LINKS` and re-run
   `pytest tests/test_scene.py`.
3. **Hardware day.** Put the tower on a ~10 cm riser. Start joint retiming at 0.5× derate
   (the default) and raise it only after clean replays. Run a few raw-vs-full pairs on the
   real tower: the contact physics is what sim cannot tell you.
4. Group size (3 vs the required 4–5): confirm staff approval in writing.

---

## 12. Reproduce

```bash
source env.sh
python -m pytest tests -q
python run_ablation.py --k 6
python run_pipeline.py --n 240
python make_media.py
python run_real.py --download 4
mjpython view_sim.py        # watch it live
```
