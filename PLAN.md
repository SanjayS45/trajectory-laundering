# EECS/ME C106A — Final Project Plan

> **Updated 2026-11-29 — current goal.** Simulate the real Hexfellow (not a UR5) through
> its own deploy stack, drive the Jenga push from the **jenga-v2** demonstrations, and get
> sim-to-real fidelity high enough that block extraction, and then stacking, works on
> hardware nearly first try. Results and the hardware checklist are in `REPORT.md` Part A.
> The plan below is the original 2026-11-23 version. Its UR5 data-cleaning pipeline is
> built (`REPORT.md` Part B) and now serves as the data-quality study.
>
> **Remaining work, in order**
>
> | When | Work |
> |---|---|
> | Before Berkeley | Monte Carlo across randomized worlds (`run_hex_montecarlo.py`); record a `view_hex.py` video for the website |
> | Hardware day 1 | Tooling (poker across the left jaws), layout per `WorldParams`, touch-calibrate the marker, carry pose away from the table |
> | Hardware day 1 | Dry runs: no tower, then push-only; compare `max_push_lag` with sim (< 0.1 mm) |
> | Hardware day 2 | Full extraction, then stacking. Log every run with its perception estimate |
> | Showcase | Live run + the sim-vs-real comparison |


## Trajectory Laundering: Kinematic Filtering & Retargeting of UMI Demonstrations, Proven on Adaptive Robotic Jenga

**Team:** Sanjay Sundaram, Maxwell Armstrong, Kenny Lineker
**Track:** Industry — Gradient Robotics × Haoru (Sastry Group), Project 3
**Written:** 2026-11-23 · **Demo:** 12/10–12/11 · **Website due:** 12/18

---

## 1. The one-sentence version

We build the pipeline that turns hundreds of hours of noisy handheld UMI human demonstrations into trajectories a real arm can actually execute — and we prove it works by making a robot play Jenga with them, where a bad trajectory doesn't just score poorly, it knocks the tower over.

---

## 2. Why these two projects belong together

Haoru's Project 3 asks for a data-cleaning and retargeting pipeline. Our original proposal was an adaptive, risk-aware Jenga manipulator. Bolting them together is not a compromise — it fixes a real weakness in each.

**What the Jenga task gives the UMI pipeline:** a data-cleaning pipeline's output quality is normally unfalsifiable. You produce a cleaned dataset, you report that 63% of episodes passed your gates, and nobody can tell whether your thresholds were right. Jenga makes the metric physical and binary. Sub-centimeter precision, contact-rich, and *failure is visible from across the room*. If your smoothing over-filters, the gripper misses the block. If your retargeting mis-maps the workspace, the arm clips a neighbouring block. If your gates let a jerky episode through, the tower falls. It is the most unforgiving acceptance test we could have picked for a trajectory cleaner, which is exactly why it is the right one.

**What the UMI pipeline gives the Jenga task:** our original proposal's weakest point was where the motions come from. Hand-scripted probing motions are a scripted pick-and-place demo wearing a costume — precisely the "chaining off-the-shelf modules" the guidelines call uninteresting. Sourcing them from filtered human demonstrations makes the motion generation a genuine technical contribution.

**The joint claim we will defend in the presentation:**

> Trajectory quality gates are not a preprocessing detail; they are the controller. We will show a monotone relationship between pipeline stage and physical task success rate on real hardware.

---

## 3. Mapping to the course rubric

The guidelines require **sensing, planning, actuation, and hardware**, on a real robot, and state that *"simulation is not allowed unless approved beforehand."*

| Requirement | How we satisfy it |
|---|---|
| **Sensing** | RealSense/Logitech → tower pose + per-block pose estimation; AR tags for frame registration; UMI wrist camera + IMU as the demo-side sensor; joint position error as a proprioceptive contact-force proxy during probing |
| **Planning** | IK feasibility gating, manipulability-aware retargeting, time-optimal path reparameterization, risk-ranked block selection |
| **Actuation** | Hexfellow arm (fallback: lab UR7e) executing retargeted trajectories with an online abort-and-retract policy |
| **Hardware** | Real arm, real tower, real cameras, real UMI gripper |

> ⚠️ **Simulation is a development tool here, never the deliverable.** MuJoCo replay is our inner loop for catching self-collisions and joint-limit violations before they reach hardware. Every headline number in the presentation comes from the physical robot. If we ever intend to *present* a simulated result, we need written staff approval first.

The course also notes it is "not particularly interested in learning." This project is overwhelmingly classical: screw theory, Jacobians and manipulability, damped-least-squares IK, Lie-group filtering, convex time-parameterization. No learned policy is required anywhere in the critical path. That is a feature — say so explicitly in the report.

---

## 4. System architecture

Six stages. Each is independently testable, which matters when the schedule collapses.

```
 UMI episode (GenRobot corpus, or our own Jenga demos)
        │
   [0] INGEST ─────── normalize schema, resample, unify frames
        │
   [1] GATE ───────── causality · continuity · smoothness · gripper validity
        │                              │
        │                              └──► REJECT (with reason code)
   [2] REPAIR ─────── despike · SE(3) smooth · gap-fill · retime
        │
   [3] RETARGET ───── workspace fit · IK feasibility · branch continuity · relax
        │                              │
        │                              └──► REJECT (unreachable)
   [4] EMIT ───────── cleaned dataset + per-episode metric manifest
        │
   [5] VALIDATE ───── MuJoCo replay (dev)  ──►  HARDWARE replay (deliverable)
                                                      │
                                              JENGA BENCHMARK
```

### Stage 0 — Ingest & normalize

Decode a GenRobot episode into a canonical in-memory record: an `(N,4,4)` array of SE(3) end-effector poses, an `(N,)` gripper-width signal, an `(N,)` timestamp vector, and a frame handle to the wrist imagery. Resample to a fixed rate. Transform from the UMI gripper-tip frame into the robot TCP frame.

**Design constraint that shapes everything downstream.** Measured from the HuggingFace API (2026-11-23):

| | |
|---|---|
| Total storage | **36.9 TB** (`usedStorage = 36,938,439,708,448`) |
| Files | ~100,000 |
| Content | 13,000+ hours, 5M+ clips, dual-arm, video-heavy |
| Access | **`gated = auto`**: terms must be accepted on HF and a token configured |
| License | CC-BY-SA-4.0 |

Downloading this is not possible on any machine we have. The pipeline therefore **streams**: fetch a shard → compute metrics → write the manifest row → delete the shard, so peak disk stays in the low gigabytes. We process a stratified sample, report throughput, and extrapolate. Video is almost all of the 36.9 TB, so if the schema allows fetching trajectories without video, that single choice cuts bandwidth by orders of magnitude — check it before writing any ingest code.

### Stage 1 — Gates

Each gate emits a scalar, a threshold, and a pass/fail. We keep the scalars even on pass, because the distribution over the corpus is itself a result worth presenting.

- **Causality / timestamp integrity.** Monotonic non-decreasing stamps, no duplicates, `dt` within tolerance of nominal, no dropouts beyond a gap threshold. Also the semantic form of causality that the project brief is pointing at: the gripper-close event must *precede* object motion, and no action sample may be contaminated by a future observation. Off-by-one temporal misalignment between the action and observation streams is a classic UMI bug and it silently poisons anything trained on it.

- **SE(3) continuity.** Per-step translation delta, and rotation delta as the geodesic angle `θ = arccos((tr(Rᵀ_t R_{t+1}) − 1)/2)`. Threshold both. This is the single highest-yield gate, because the dominant UMI failure mode is a visual-SLAM relocalization jump — the pose teleports a few centimetres and snaps back. It looks fine in a video and is catastrophic on hardware.

- **Smoothness.** Finite-difference velocity, acceleration and jerk on translation; the angular equivalents via the logarithmic map on SO(3). Gate on peak jerk, but *rank* on **SPARC** (spectral arc length) — a dimensionless smoothness measure from the human-movement literature that is invariant to the duration and amplitude of the motion. A raw jerk threshold punishes fast demos for being fast; SPARC does not. Use both: jerk as the hard reject, SPARC as the quality score.

- **Gripper signal validity.** Width within the mechanism's physical range, open/close rate below the mechanism's physical maximum, no NaN or stuck-sensor runs.

- **Tracking confidence.** If GenRobot ships a SLAM covariance or confidence channel, gate on it directly — it is strictly better information than anything we can infer. *(To confirm during schema inspection.)*

### Stage 2 — Repair

The project brief explicitly asks us to "fix data that can be fixed." The judgement call throughout is **repair vs. split vs. reject** — and we log which we chose, per episode.

- **Despiking.** Hampel filter (median absolute deviation over a sliding window) on the delta signal. Isolated single-frame outliers are replaced; sustained excursions are not outliers, they are the demonstration, and must survive.

- **SE(3)-aware smoothing.** Do **not** low-pass the quaternion components independently — it denormalizes the quaternion and warps the rotation. Two correct options: a Savitzky–Golay filter applied in the Lie algebra to the increments `log(Rᵀ_t R_{t+1})`, or a constant-acceleration Kalman filter with an RTS backward smoothing pass on the manifold. **Choose the RTS smoother.** It is zero-phase (no lag), it gives a principled uncertainty estimate for free, and it is a far stronger story in the report than "we ran a Butterworth."

- **Gap filling.** Short gaps bridged with minimum-jerk interpolation — SLERP on rotation, quintic Hermite on translation. Long gaps are *not* filled; the episode is **split** into two valid sub-episodes. Fabricating a second of robot motion across a dropout is how you poison a dataset.

- **Retiming.** The key insight that separates this from naive smoothing: **the path and the timing are different objects.** A large fraction of "jerky" UMI data has a perfectly good geometric path executed at a speed no arm can track. So reparameterize by arc length, then apply **TOPP-RA** to find the time-optimal traversal subject to the robot's actual velocity and acceleration limits. The demonstration's shape is preserved exactly; only its schedule changes. This recovers episodes a smoothing-only pipeline throws away, and recovering data is the point.

### Stage 3 — Embodiment retargeting

Human hand ≠ robot end effector. This stage is where the robotics is.

- **Frame calibration.** Fixed transform from the UMI gripper tip to the robot TCP, solved once from a calibration routine (an `AX = XB` hand-eye solve if the mounting is not directly measurable).

- **Workspace placement.** Human demos roam outside the arm's reach. Rather than a hand-tuned offset, solve a small 6-DOF optimization for the single rigid placement of the demonstration frame that **maximizes the fraction of IK-feasible waypoints**. One cheap global search per task family, then per-waypoint relaxation handles the remainder.

- **IK feasibility gating.** Per waypoint: (a) does a solution exist within joint limits; (b) is manipulability `√det(JJᵀ)` above a floor; (c) is the Jacobian condition number below a ceiling — stay away from singularities, where a smooth Cartesian path becomes a violent joint path; (d) self-collision free; (e) **joint-space branch continuity** between consecutive waypoints. (e) is the one most implementations miss: a per-waypoint IK solver will happily return an elbow-up solution at step *k* and elbow-down at step *k+1*, and the arm will try to slam between them. Enforce it by seeding each solve with the previous solution and rejecting any step whose joint-space delta exceeds a bound.

- **Bounded relaxation.** Where a waypoint is infeasible, deviate — but minimally and in the direction the task does not care about. Most manipulation is symmetric about the gripper's approach axis, so relax rotation about tool-Z first. Formulate as task-prioritized damped-least-squares with per-DOF weights, so the relaxation order is an explicit, defensible modelling choice rather than a side effect.

- **Joint-space post-check.** Re-check velocity, acceleration and jerk limits *in joint space* after retargeting, because Cartesian smoothness does not imply joint smoothness near singularities.

### Stage 4 — Emit

Three buckets with full provenance:

- **ACCEPT** — passed every gate untouched.
- **REPAIRED** — passed after Stage 2/3 intervention, with the exact list of repairs applied.
- **REJECT** — with a machine-readable reason code.

Output the cleaned episodes in the original schema plus a Parquet sidecar manifest carrying every gate scalar for every episode. **The reason codes are a deliverable in their own right** — Gradient's actual question is not just "which data is good" but "what is wrong with the rest and should we change how we collect it." A histogram of rejection reasons across the corpus is the most useful single artifact we can hand them, and it costs us nothing extra to produce.

### Stage 5 — Validate: sim first, then transfer

Our working method is **prove it in simulation, then transfer to the real demo.** Simulation is the inner loop — fast, free, and safe to break. Hardware is the outer loop and the deliverable.

**Gate 1 — MuJoCo replay** against the Hexfellow URDF. Every retargeted trajectory must clear simulation before any hardware operator touches it:

- joint position/velocity/acceleration limits respected throughout
- zero self-collisions and zero environment collisions
- Cartesian tracking RMSE below threshold when the trajectory is executed by the same controller the real arm will use
- no singularity traversal (condition number stays bounded along the whole path)

A trajectory that fails any of these never reaches the robot. This is not just a dev convenience — it is the safety interlock that makes it reasonable to run human-derived motions on a real arm near a real tower, and it is what makes the 3-hour robot booking cap survivable. Hardware time is the scarcest resource in this project; every hour spent discovering in the lab something MuJoCo would have told us in two seconds is an hour we do not get back.

**Gate 2 — Hardware replay** on the real arm. This is the deliverable and the source of every headline number.

**Closing the sim-to-real gap.** The transfer is deliberately *easy by construction*, and keeping it that way is a design obligation:

- The pipeline emits **joint-space trajectories**, not torques or learned policies, so there is no dynamics gap to cross — only kinematics and timing, which simulate faithfully.
- The same URDF drives both the retargeting IK and the MuJoCo model, so a feasibility result in sim is a feasibility result on hardware by construction.
- TOPP-RA retiming uses the *real* robot's published velocity and acceleration limits, derated by a safety factor (start at 0.5 and raise it only once hardware replay is clean).
- What will *not* transfer, and we should expect it: contact forces, friction at the block interface, and tower-collapse dynamics. **Do not attempt to simulate the Jenga contact physics** — tuning MuJoCo contact parameters to match a real wooden tower is a research project in itself and we have 17 days. Simulation validates the *trajectory*; the real tower validates the *task*. Keeping that boundary sharp is what keeps the schedule intact.
- Log the same metrics in both, so the sim-vs-real discrepancy is itself a measured quantity we can show. A slide quantifying where sim predicted hardware correctly and where it did not is a strong "Design and Understanding" result.

**Gate 3 — The Jenga benchmark**, below.

> ⚠️ Reminder on framing: the course requires the *demonstration* to be on real hardware. Simulation appearing in the report as development methodology and as a measured sim-to-real comparison is fine and good. A headline result that exists only in simulation needs prior written staff approval.

---

## 5. The Jenga benchmark — our evaluation instrument

This is the experiment the whole project builds toward, and it is what makes the presentation land.

**Protocol.** Collect 30–50 UMI demonstrations of a human extracting blocks from a tower. Process every demonstration under three conditions and execute all three on hardware:

| Condition | Processing |
|---|---|
| **A — Raw** | Direct replay of the recorded pose stream |
| **B — Filtered** | Stages 1–2 only (gates + repair) |
| **C — Full** | Stages 1–3 (gates + repair + retargeting) |

**Measure, per condition:** IK-feasible waypoint fraction · execution success (block extracted) · tower-collapse rate · peak joint jerk · Cartesian tracking RMSE · abort rate.

We expect monotone improvement A → B → C. **That table is the result of the project.** It converts "we wrote a data cleaner" into "we measured, on hardware, how much each stage of trajectory processing is worth." Even a partial sweep — fewer demos, two conditions — is a publishable-shaped finding and is enormously more compelling than a working demo with no ablation.

**The online layer** (carried over from our original proposal, and what makes this closed-loop rather than open-loop playback):

1. Perceive the current tower; estimate per-block poses.
2. Rank candidate blocks by extraction risk (geometric accessibility, estimated load-bearing role, neighbour contact).
3. Transform the selected demonstration trajectory onto *this* tower's pose.
4. Execute the push while monitoring joint position error as a disturbance/contact-force proxy — the Hexfellow has no joint torque sensors, so a disturbance observer on tracking error is the available channel — and watching for visual tower motion.
5. **Abort and retract** if resistance or tower motion exceeds threshold; re-rank; try the next block.

Step 5 is what makes this *adaptive* rather than a replay, and it is the sentence in the presentation that distinguishes us from a pick-and-place demo.

---

## 6. Schedule — 17 days to demo

Today is **Monday 2026-11-23**. Presentations are **12/10–12/11**. This is tight, so the sequencing is deliberate: everything that can be done without hardware is front-loaded into the Thanksgiving window, and hardware time is reserved for the things that genuinely need it.

| Dates | Work | Owner |
|---|---|---|
| **Nov 23–25** | **Unblock.** Free disk space / source an external SSD. Create the conda env. Pull a *small* GenRobot shard and reverse-engineer the schema. Obtain the Hexfellow URDF. Confirm hardware access and **book arm time immediately** — the 3-future-hour booking cap means booking is a recurring chore, not a one-off. | All |
| **Nov 26–30** | Stages 0–2. Unit tests against **synthetic trajectories with injected faults** (known SLAM jumps, known dropouts, known spikes) — this is how we validate the gates without needing ground truth on real data. | Sanjay |
| **Dec 1–3** | Stage 3 retargeting + IK gating. MuJoCo replay harness. **Check-In 2 falls this week** — bring the metrics dashboard and the synthetic-fault test results. | Kenny |
| **Dec 4–6** | Collect UMI Jenga demonstrations. First hardware replay. ⚠️ **ISG support ends 12/4** — any kernel-driver or container issue must be raised *before* this date. | Maxwell |
| **Dec 7–9** | Jenga online layer (tower perception, risk ranking, abort policy). Run the three-condition ablation. **Record video throughout** — the website needs it and there is no time to re-shoot. | All |
| **Dec 10–11** | Showcase. 10 min presentation + 3 min Q&A. All members present for the full block. | All |
| **Dec 12–18** | Website report. | Sanjay |

**Division of labour**

- **Sanjay** — pipeline stages 0–2, scoring and manifest, website, integration.
- **Maxwell** — hardware, calibration, UMI data collection, physical test rig, probing controller.
- **Kenny** — retargeting and IK (stage 3), MuJoCo harness, ablation experiments.

---

## 7. Risks and pre-planned fallbacks

The guidelines advise proposing something difficult with a plan to scale down. Here is the scale-down ladder, in the order we would descend it.

| Risk | Fallback |
|---|---|
| **Hexfellow unavailable or arrives late** | Retarget to a lab UR7e (5 available). **This is why the pipeline is URDF-parameterized from day one** — swapping the robot must be a config change, not a rewrite. This is the single most important architectural decision in the project; make it on day one or pay for it on December 8th. |
| **Corpus too large to process meaningfully** | Pipeline correctness does not depend on seeing all 10,000 hours. Process a representative subset, report measured throughput (episodes/hour/core), and extrapolate. Scale is an engineering claim, not a research one. |
| **Full Jenga tower too precise for the arm** | Fall back to the oversized wooden-block tower already in our original proposal. Standard Jenga becomes the stretch goal. |
| **UMI gripper data collection slips** | Collect demonstrations by kinesthetic teaching or teleoperation instead. The pipeline does not care about the provenance of a pose stream — only the Jenga-specific demos are at risk, and the GenRobot half continues unaffected. |
| **Online abort policy unreliable** | Demo open-loop replay of retargeted trajectories, present the ablation table as the result, and show the abort policy as work-in-progress. The ablation alone carries the project. |
| **Everything slips** | Minimum viable deliverable: Stages 0–2 working on real data + hardware replay of filtered-vs-raw on a small demo set. Still satisfies sensing/planning/actuation/hardware. |

---

## 8. Open items requiring action from the team

These need a human; I cannot resolve them.

1. **🔴 Disk space — hard blocker.** This machine has **2.7 GB free of 228 GB (99% full)**. No meaningful subset of a ten-thousand-hour dataset fits. Nothing downstream can start until this is fixed. Either free ~100 GB or get an external SSD. **This is the critical-path item for the next 48 hours.**
2. **Group size.** Guidelines require 4–5; we are 3. Our original proposal flagged we would seek staff approval — confirm it was granted, in writing.
3. **Grad section.** If any of us is in 206A, the whole team is graded at the graduate bar ("two grade steps better"). Confirm which applies.
4. **Materials.** The purchase deadline (11/20 12pm) has **passed**, so there is no budget route to a Jenga set or blocks. Source them personally.
5. **Hexfellow access.** Confirm with Haoru/Gradient: physical location, availability window, URDF, control API, and whether a joint-position streaming interface exists. The URDF is needed before Stage 3 can start.
6. **Dual-counting.** If this work overlaps another course or existing research, the guidelines require declaring which components predate the project.
7. **Sim approval.** If we want to present *any* simulated result, request written approval now.

---

## 9. What makes this an A project rather than a B

- **The ablation.** Most teams show a working demo. We show a working demo *plus* a controlled measurement of why each pipeline stage matters, on hardware. That is the difference between "it works" and "we understand it."
- **Honest rejection reporting.** Reporting what fraction of the corpus is unusable, and precisely why, is more valuable to Gradient than an optimistic pass rate — and it demonstrates the engineering judgement the rubric's "Design and Understanding" axis is asking about.
- **Depth over breadth.** The guidelines explicitly penalize chaining off-the-shelf modules. The RTS smoother on SE(3), the TOPP-RA retiming, and the branch-continuity constraint are all things we derive and implement, not import.
- **The failure modes are the content.** Jenga fails loudly and legibly. A 10-minute talk built around "here is the trajectory that knocked the tower over, here is the gate that now catches it, here is the tower standing" will land far better than a success montage.
