# Full C106a cohort: filter results

Every recording in the [generation-pinned inventory](../filtering-checkpoint/mcap-inventory.json) was run through `filter_cohort.py`, resuming from the 18-session checkpoint. **1,049 of 1,051 recordings were filtered and all 1,049 passed the export check; 2 failed on input; none are pending.** The filtered recordings cover 21.7 hours.

## Can the HexFellow reproduce the recording?

**998 recordings contain a verified reachable clip, 44 need review and 9 have no consecutive accepted paired positions.** Of the 998, 937 have a verified interval of at least 0.5 seconds, and 318 have one of at least one second. These are lengths of the intervals actually demonstrated by the screen. The [decision table](clip-retargeting.csv) identifies the interval, placement and evidence for each result. The [verified totals](clip-validation.json) cover all 1,051 recording IDs and 3,139 pinned MCAP files.

The complete-path screen admitted 417 recordings with aligned source inputs. At the standard virtual placement, three passed every paired waypoint and 414 required a change. The other 634 had a full-path source block. A passing excerpt does not establish table clearance, grasp success or hardware readiness.

The [per-recording retargeting report](retargeting.csv) checks the full bimanual path for every task. It gives the source decision, the outcome of inverse kinematics (IK) at the reference placement, and any task simulation or driver results. A source block applies to the full path as exported. Continuous portions may still be usable. Untested means the required evidence was unavailable. [How to run and interpret the checks](../../work/umi-demo/RETARGETING.md)

The [clip screen](clip-screen.csv) counts uninterrupted paired-hand position intervals and distinguishes complete paths, partial candidates, missing inputs and recordings with no paired motion. [Candidate start and end times](candidate-intervals.csv) use the recording clock. The [clip retargeting results](clip-retargeting.csv) identify recordings with an actual passing interval at a tested placement.

The [recovery audit](input-recovery.json) records what could be read when the whole export failed, including the outcome for each MCAP file in the two sessions with missing tracking. The recovery pass found a joined, IK-valid window in 14 of the 15 incomplete exports. It filtered eight tracked files across the two initially failed sessions and retained a missing-tracking decision for one file in each. The remaining incomplete export had no consecutive accepted paired positions. The [window report](clip-probes.csv) records the measured times and the IK results where we tested shorter excerpts.

## Repair validation

We injected 754 above-threshold spikes and freezes into previously accepted movement from one fresh recording on each of the five devices. The filter repaired 670 faults, withheld 84 and missed zero in this experiment. The worst accepted repair differed from the hidden tracker measurement by 1.25 mm. This test measures reconstruction of known samples under two fault types. [Recording IDs, selection and per-device results](repair-holdout.json)

## Hand-position samples

| Decision | Samples | Share |
| --- | ---: | ---: |
| Kept (raw tracker XYZ) | 13,637,985 | 97.17% |
| Interpolated | 32 | 0.0002% |
| Withheld for review | 397,193 | 2.83% |

A withheld sample is one the filter would not vouch for. Its candidate XYZ is blank in `timeline.csv` and `poses.csv`. It is not necessarily wrong: a genuine fast movement can trip the step detector. Kept means no check fired, not that the position was independently confirmed.

Withheld share per recording: median 0.027%, 90th percentile 5.29%, 99th percentile 50.1%.

## Recordings by quality

Tiers group recordings by their share of withheld samples. The cut points are for browsing, not filter thresholds.

| Tier | Meaning | Recordings | List |
| --- | --- | ---: | --- |
| Clean | Every hand-position sample kept | 424 | [1-clean.csv](by-quality/1-clean.csv) |
| Minor | Under 1% of samples withheld | 387 | [2-minor.csv](by-quality/2-minor.csv) |
| Moderate | 1% to 10% withheld | 173 | [3-moderate.csv](by-quality/3-moderate.csv) |
| Heavy | Over 10% withheld, some kept | 60 | [4-heavy.csv](by-quality/4-heavy.csv) |
| All withheld | No sample kept | 5 | [5-all-withheld.csv](by-quality/5-all-withheld.csv) |
| Failed | Input error, not filtered | 2 | [6-failed.csv](by-quality/6-failed.csv) |

## Recordings by task (from narration)

| Task | Meaning | Recordings | List |
| --- | --- | ---: | --- |
| Bottle candidate | Narration matches the bottle task | 615 | [bottle_candidate.csv](by-task/bottle_candidate.csv) |
| Unclear task | Narration missing or ambiguous | 430 | [unknown.csv](by-task/unknown.csv) |
| Other task candidate | Narration suggests a different task | 4 | [other_task_candidate.csv](by-task/other_task_candidate.csv) |

Speech screening is a hint. Confirm task labels against wrist video before counting cohort coverage.

## Quality tier by task

| Tier | Bottle candidate | Unclear task | Other task candidate | Failed / no label |
| --- | ---: | ---: | ---: | ---: |
| Clean | 330 | 93 | 1 | 0 |
| Minor | 177 | 208 | 2 | 0 |
| Moderate | 87 | 85 | 1 | 0 |
| Heavy | 21 | 39 | 0 | 0 |
| All withheld | 0 | 5 | 0 | 0 |
| Failed | 0 | 0 | 0 | 2 |

## Quality tier by device

| Device | Clean | Minor | Moderate | Heavy | All withheld | Failed | Total | List |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| UMI003 | 3 | 7 | 6 | 3 | 0 | 0 | 19 | [UMI003.csv](by-device/UMI003.csv) |
| UMI005 | 112 | 87 | 44 | 24 | 2 | 1 | 270 | [UMI005.csv](by-device/UMI005.csv) |
| UMI006 | 131 | 78 | 68 | 8 | 1 | 0 | 286 | [UMI006.csv](by-device/UMI006.csv) |
| UMI007 | 55 | 143 | 43 | 18 | 0 | 0 | 259 | [UMI007.csv](by-device/UMI007.csv) |
| UMI008 | 123 | 72 | 12 | 7 | 2 | 1 | 217 | [UMI008.csv](by-device/UMI008.csv) |

## Shortlists

- [Bottle source-quality shortlist](replay-ready.csv) (505): bottle candidate, clean or minor tier, and a joined sensor timeline. A starting point for retargeting; withheld spans in minor recordings should still be treated as gaps.
- [Sensor-alignment warnings](sensor-alignment-warnings.csv) (13): poses filtered, but jaw encoders and fingertip forces could not be joined, so there is no `timeline.csv`.
- All withheld: `UMI005_20261122T082527Z`, `UMI005_20261122T082547Z`, `UMI006_20261122T082418Z`, `UMI008_20261122T082634Z`, `UMI008_20261122T082649Z`. All five start between 08:24 and 08:27 UTC on November 22, on three devices. Several of the heaviest recordings below start in the same window, which points to a tracking outage rather than the filter.
- Failed: `UMI005_20261121T224635Z` (ValueError: No tracking poses, chunk 3 of 8); `UMI008_20261122T222007Z` (ValueError: No tracking poses, chunk 2 of 2). The named chunk has no `/tracking/poses` messages even though its cameras and sensors recorded normally; the filter rejects the whole recording.
- Other task candidates: `UMI005_20261122T235706Z`, `UMI005_20261123T011638Z`, `UMI005_20261123T013526Z`, `UMI006_20261122T025844Z`.

Recordings with the largest withheld share, excluding the all-withheld tier:

| Recording | Task | Withheld | Duration (s) |
| --- | --- | ---: | ---: |
| `UMI005_20261121T174003Z` | unknown | 81.0% | 16 |
| `UMI006_20261122T082404Z` | unknown | 66.4% | 10 |
| `UMI005_20261122T195404Z` | unknown | 56.4% | 248 |
| `UMI005_20261122T194852Z` | unknown | 54.7% | 227 |
| `UMI007_20261122T082810Z` | unknown | 53.4% | 6 |
| `UMI007_20261122T082757Z` | unknown | 50.1% | 9 |
| `UMI008_20261122T235211Z` | unknown | 45.7% | 389 |
| `UMI003_20261123T004451Z` | unknown | 42.3% | 7 |
| `UMI008_20261123T010118Z` | unknown | 41.9% | 201 |
| `UMI005_20261122T204727Z` | unknown | 34.4% | 200 |

## Why samples were withheld

[review-events.csv](review-events.csv) lists every decision with the hand, time range and absolute log timestamps for video lookup.

| Event | Decision | Count | Seconds covered |
| --- | --- | ---: | ---: |
| unexplained_position_step | review | 16,958 | 181.2 |
| constant_position_review | review | 2,816 | 1,603.4 |
| frozen_position_then_jump | review | 932 | 2,491.3 |
| orientation_step | review | 127 | 1.5 |
| timestamp_gap | review | 84 | 34.4 |
| invalid_pose | review | 20 | 223.7 |
| sensor_alignment | review | 13 | 1,884.6 |
| frozen_position_then_jump | repaired | 2 | 0.4 |
| isolated_spike | review | 1 | 0.0 |

Sudden position steps are the most frequent event but each covers one or two samples. Freezes followed by a jump, and long constant-position stretches, account for most withheld time. `sensor_alignment` time is the span of recordings whose sensor join failed; their poses are still filtered.

## Files

| File | Contents |
| --- | --- |
| [recordings.csv](recordings.csv) | One row per recording: `per-recording.csv` plus device, withheld %, quality tier and bottle shortlist flag |
| [per-recording.csv](per-recording.csv) | Unmodified output of `report_dataset.py` |
| [summary.json](summary.json) | Cohort totals |
| [verified-exports.csv](verified-exports.csv) | Output of `verify_filtered.py` |
| `report.html` | Download and open locally for the generated cohort report |
| `by-quality/`, `by-task/`, `by-device/` | The same rows split by category |
| `sessions/<device>/<recording>/` | `audit.json` (every decision and evidence), `segments.csv` (kept and withheld runs per hand), `screen.json` (narration and task hint) |

The complete per-sample exports (about 8 GB of `poses.csv` and `timeline.csv`) are on the original output drive. To regenerate them from the bucket, run [the cohort filter](../../work/bottle-quality/filter_cohort.py) as described in the [checkpoint instructions](../filtering-checkpoint/README.md#run-from-the-checkpoint). The [mounted-gripper demo](../UMI%20mounted%20demo/) includes its own compressed input timeline. The categorization command below builds these summary tables from finished exports.

## Reproduce

Follow *Run from the checkpoint* in the [checkpoint README](../filtering-checkpoint/README.md), then:

```bash
.venv/bin/python work/bottle-quality/categorize_cohort.py ~/umi-all-sessions outputs/full-cohort
```
