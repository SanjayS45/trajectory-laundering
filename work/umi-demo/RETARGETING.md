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
