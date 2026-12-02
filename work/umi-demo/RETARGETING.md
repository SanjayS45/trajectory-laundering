# Can the HexFellow reproduce this recording?

Start with the [per-recording results](../../outputs/full-cohort/retargeting.csv). Search for the session ID and read `retargeting_status` and `input_reason`. Decisions apply to the **whole recorded path, with both mounted UMI grippers**. The speech label is useful for finding a task and has no effect on these checks.

| Report field | What the filter tests |
| --- | --- |
| `full_path_input` | Both hands need accepted or repaired XYZ, finite unit wrist quaternions, increasing pose timestamps, and a pair of jaw encoders per hand. Pose and interior encoder gaps may span at most 100 ms. Encoder data must reach within 30 ms of both ends. Each joined encoder sample must be at most 100 ms old and available at the pose time. |
| `reference_ik` | Sample the entire path at 25 Hz. Solve both seven-joint arms with joint limits. At each waypoint, both wrists must track within 10 mm and 8°, and all 14 arm commands and four jaw commands must fit the model's actuator ranges. Columns give the number of offending waypoints and the first failure time in recording seconds. |
| `task_ik_and_range`, `task_motion_flagged_waypoints` | An available bottle-contact run tests the intended task placement. The physics replay also measures wrist tracking, joint motion and collisions. A clearance rehearsal has a separate result because it moves the object away. |
| `task_driver_limits` | A software driver audit checks finger travel and speed for the exact command file. The report matches its SHA-256 and waypoint count. |
| `hardware_replay` | Physical replay remains untested in this report. Object grasp and task completion require separate evidence. |

`source_blocked` means at least one required input is missing or withheld somewhere on the full path. The recording and its usable portions stay available. Look in the session's `segments.csv` for kept and withheld position intervals. `source_untested` means the available files could not establish the full input check. `revise_reference_placement` means the solver missed one or more waypoints at that placement. Another registration or initial posture can change the result. `revise_tested_task_mapping` means at least one check failed on the task-specific trajectory.

The standard placement anchors the left hand's first grasp point at the fixture's nominal table location. It preserves the recorded hand separation and relative wrist rotations, uses the configured per-hand approach axes and estimated tracker-to-grasp offsets, and drops the bottle-specific frame corrections. The report identifies the reference fixture by SHA-256. A reference IK pass covers kinematics at that placement. Physics, object contact and driver limits each need their own evidence. The [bottle replay](../../outputs/Recorded%20cap%20alignment/late-mid/feasibility.json) illustrates how a task-specific registration can pass IK while the dynamic motion still needs work.

## Run on the team's full exports

Use the [mounted-gripper setup](../../outputs/UMI%20mounted%20demo/README.md#reproduce-locally) for the submodule, Python environment and Hunter's meshes. Point `--exports` at the folder containing `SESSION_ID/timeline.csv` for each recording. The command reads existing exports locally and writes a small CSV. It does not need the raw videos.

```bash
.venv-umi/bin/python work/umi-demo/cohort_status.py \
  --recordings outputs/full-cohort/recordings.csv \
  --exports ~/umi-all-sessions --exports 'outputs/UMI mounted demo' \
  --hunter-dir "$HUNTER_DIR" \
  --run 'outputs/Recorded cap alignment/late-mid' \
  --run 'outputs/UMI mounted demo/clearance' \
  --driver-report 'outputs/UMI driver bridge/bench-runs.json' \
  --out /tmp/retargeting.csv
```

New raw-filter runs also store the source decision in each session's `audit.json`. The regular `categorize_cohort.py COHORT_DIR OUT_DIR` step reads the finished timelines and writes `OUT_DIR/retargeting.csv`. It accepts the same model, fixture and simulation options shown above. Without a model, reference IK stays untested. Without a saved task run, task-specific checks stay untested.

## Can any portion of a recording be retargeted?

[Clip decisions](../../outputs/full-cohort/clip-retargeting.csv) preserve every session. Use the decision column to select data. A positive result includes consecutive paired targets within the IK tolerances and actuator ranges at one placement. The timestamps identify the passing portion. Check dynamics, collisions and object contact separately.

- **has_kinematic_clip** means a whole-path solve or an independently anchored window produced a passing interval. A window can start at a different robot posture or anchor than the original full recording.
- **exclude_no_paired_motion** means the saved source decisions contain no two consecutive accepted positions for both hands at once.
- **exclude_current_export** means the current export lacks a required stream or failed the source filter. A replacement export can change this decision. A verified local sensor join takes precedence for that window.
- **review** means the current checks have no positive witness. A local IK solver, one window, or a handful of translations cannot establish geometric impossibility at every placement.

The [source-interval inventory](../../outputs/full-cohort/candidate-intervals.csv) gives every uninterrupted overlap of accepted hand-position samples. This includes interpolated positions. For cloud spot checks the window extractor uses only measured, accepted positions, fetches indexed chunks from pinned object generations, and joins the wrist and encoder data on the recording clock. All four jaw references use the same checks as the full retargeter. The short-window IK probe tries the nominal fixture and, if needed, four shared translations in meters. Each probe retains the best contiguous run and the chosen translation. Some qualifying intervals can be shorter than a meaningful manipulation.

From the repository root, replace the environment and export directories with your own setup. Retain each probe directory to reproduce the reported time intervals.

```bash
python work/umi-demo/clip_screen.py outputs/full-cohort outputs/full-cohort
# Filter environment with authorized gcloud and the dependencies used for the cohort
python work/bottle-quality/restore_pending.py --report /path/to/baseline-retargeting.csv --out /path/to/restored
python work/bottle-quality/probe_clips.py --out /path/to/probes
# Mounted robot environment with Hunter's meshes
python work/umi-demo/check_clips.py /path/to/probes --hunter-dir "$HUNTER_DIR"
python work/bottle-quality/recover_inputs.py --out /path/to/recovery --audit-output outputs/full-cohort/input-recovery.json
python work/umi-demo/check_clips.py /path/to/recovery --hunter-dir "$HUNTER_DIR"
python work/umi-demo/clip_results.py outputs/full-cohort /tmp/clip-retargeting.csv --probes /path/to/probes --probes /path/to/recovery --window-report /tmp/clip-probes.csv
```

To probe a second window for unresolved partial recordings, pass `--unconfirmed /path/to/probes` to the extractor with a fresh output directory. Run the IK checker there, then give both probe directories to the report using repeated `--probes` options. To regenerate the original list of 421 outstanding recordings, use the retargeting report at commit `67d5f92`.

When the full-session join fails, the recovery pass uses accepted hand-position intervals and repeats the exact timestamp and sensor checks on an indexed window. For an input with a tracking error, each pinned MCAP file goes through the position filter individually. The recovery audit records each file outcome and keeps intervals within file boundaries. It never interpolates across an empty file.

For complete position candidates that fail the reference placement or input checks without a passing pair, run `local_clip.py SESSION /path/to/SESSION/timeline.csv.gz --out /path/to/local --hunter-dir "$HUNTER_DIR"`. It tests up to seven one-second windows. Pass this output directory to `clip_results.py` alongside the other probes. The [window report](../../outputs/full-cohort/clip-probes.csv) includes the selected window, its placements and its longest passing span per extraction. A failed test withholds that window at those placements. Use a positive row’s own timestamps and placement for subsequent replay checks.

Run `python work/umi-demo/verify_clip_results.py outputs/full-cohort` to reconcile all recording IDs against the pinned bucket inventory, recompute hand-sample decisions from the archived segments, check coverage, and verify that each passing interval lies within accepted source motion.
