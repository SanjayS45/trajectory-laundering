# Right fingertips on the recorded bottle cap

[Watch the synchronized replay](original-and-retargeted-cap.mp4) or [see both views at 24.66 seconds](grasp-at-24-66s.jpg). The left panel is the original right wrist camera. The right panel shows saved physics states matched to the camera timestamp on the recording clock. The clip covers recording seconds 9–26 and pauses at the separation. The full open-loop simulation used all 71.02 seconds of UMI006_20261121T191133Z.

[Watch the bottle tip and the right finger contact the table](../../Table%20height%20sensitivity/README.md). The comparison also shows what happens when the same commands run against a lower table.

**Physical demo status.** Use the video for the demo. The recorded trajectory needs further work before hardware replay. All 1,777 paired poses passed inverse kinematics, but 75 waypoints were flagged during motion. The right tool contacted the simulated table at 33 intervals between recording seconds 24.99 and 26.27. Registration used a simulated camera. The lab setup still needs measured table and tool frames, jaw calibration and a verified driver. [Run summary](feasibility.json) · [Per-waypoint checks](frame-review.csv)

The blue cap skirt lies between the two inner pad faces, roughly three quarters of the way from their bases to their tips. The median image estimate was 77% in the early loaded grasps and 76% in the later hold. At 24.66 seconds the bottle neck is visibly clear and the cap is still in the original right hand. The two original fingertip loads were 1.56 N and 1.53 N at that time.

The recording had 6,390 observed paired wrist poses. Its relative wrist rotations and jaw opening and shear changes drive the replay. The registration uses the wrist camera, the Hunter pad geometry, and the predicted seat of the simulated bottle. The 39 mm simulated cap provides the image scale. The right reference pitch and roll are about −17° and +18°, and the right opening offset is +2.84°. We fitted a time-varying right position correction before the carry. It stays fixed from 23.84 to 25.85 seconds. The simulator receives precomputed joint commands throughout. Actual tracker-to-pad depth, cap dimensions and initial thread engagement still need bench measurements.

| Observed in the simulator | Result |
| --- | --- |
| Both right pads simultaneously touch the cap during the 20.45–23.80 s hold | 64 / 84 sampled poses after adjustment. The previous one-turn replay had 0 / 84. |
| One turn of initial engagement | Peak 245° during the first opening attempt (previously 250°). The cap stayed threaded. The bottle crossed 45° of tilt during the pull at 24.67 s. |
| Half a turn of initial engagement, same hand commands | The cap unlocked at 19.44 s. At 24.67 s only one right pad touched it. The grasped cap never cleared the mouth at a sampled pose in the 24.15–25.32 s carry. |

[One-turn measurements](one-turn.csv) · [Half-turn measurements](half-turn.csv). Each row gives the original recording time, signed axial clearance from the cap bottom to the mouth, lateral displacement, and per-pad shell contact at the sampled state. A held removal requires both pads touching, an unlocked thread and geometric clearance, axially or laterally. The measured cap turn stops accumulating when the threaded guide unlocks.

From the repository root, use the environment and Hunter assets described in the [mounted UMI demo](../README.md). Run the replay with the same table height and a fresh output directory.

```bash
python work/umi-demo/replay.py --hunter-dir /path/to/hunters/mujoco \
  --fixture 'outputs/UMI mounted demo/recorded-cap/fixture.json' \
  --fixture-height-offset-mm -5 --out /tmp/recorded-cap-grasp
```

To reproduce the half-turn comparison, add `--cap-turns 0.5` and choose a second output directory. The archived [fixture](fixture.json) includes the grasp alignment and its derivation.
