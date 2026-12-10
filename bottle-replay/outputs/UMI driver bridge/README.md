# UMI006 bottle replay on Zi’s controller and Raj’s gripper driver

Two software rehearsals completed the full 71.39-second replay. Three development runs stopped on stale gripper feedback or loss of the arm control session. Both simulated grippers reported that all four servos were released at the end of each run. Zi’s controller solved the arm commands using ideal joint-position feedback. Raj’s two simulated boards moved the jaws and reported sensor readings. The bench does not model bottle contact. [Bench runs](bench-runs.json)

| Finding | Result |
| --- | ---: |
| Named arm/jaw waypoints checked | 1,777 |
| Waypoints where the requested jaw position would be limited | 174 |
| Intervals above the default 30°/s finger speed on at least one hand | 559 of 1,776 |
| Physical devices opened | 0 |

The simulated mounting assigns shear sign +1 to both boards. The per-hand position counts overlap. The left hand reached its range limit at 87 poses and its contact floor at one. The right hand reached its range limit at 162 poses. The first speed violation ends at recording time 4.399 s. The first range violation is at 4.639 s. [Per-waypoint measurements](waypoints.csv)

**What Zi needs for the lab.** Verify both board-to-hand assignments and shear signs on the mounted grippers. Use that mapping to revise the flagged jaw targets and retime both arms and hands together where the fingers would lag. Recompute the trajectory with the real tabletop registration and check the existing simulated table contact before attempting physical replay. [Bridge setup](../../work/umi-bridge/README.md) · [Recorded table contact](../Table%20height%20sensitivity/README.md)
