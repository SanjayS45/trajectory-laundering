# HexFellow bottle replay

[Download the presentation with visible video controls](outputs/C106A%20-%20Playable%20video%20presentation.html) and open the saved HTML file in Chrome. All slides and four videos are inside the file. Use the arrow keys to present. [Editable PowerPoint](outputs/C106A%20-%20Retargeting%20UMI%20demonstrations.pptx)

**December 1 lab demo.** The [mounted UMI gripper replay](outputs/UMI%20mounted%20demo/README.md) includes the full bottle simulation, camera registration, per-frame feasibility checks, and instructions for Zi’s workstation. The [cohort report](outputs/full-cohort/README.md) accounts for all 1,051 recordings. The [clip decision table](outputs/full-cohort/clip-retargeting.csv) gives timestamps for 998 recordings with a reachable excerpt, identifies 44 for review and excludes nine lacking paired motion.

[Watch the original recording beside the simulation at the bottle tip and table contact](outputs/Table%20height%20sensitivity/README.md). This page includes all five table-height runs and the earlier set-down at 30.7 seconds.

[Run the arm and UMI gripper driver rehearsal](work/umi-bridge/README.md) or [inspect the per-waypoint driver limits](outputs/UMI%20driver%20bridge/README.md).

## Earlier GP80 simulation

**[Download and watch the 43-second replay (MP4, 8.6 MiB)](https://github.com/maxwellarmstrong/c106a-hexfellow-bottle-replay/releases/download/v1.0.0/bottle-replay.mp4)**

[![Side-by-side view of the UMI cameras and the HexFellow holding the bottle](outputs/HexFellow%20wrist%20replay/replay-preview.jpg)](https://github.com/maxwellarmstrong/c106a-hexfellow-bottle-replay/releases/download/v1.0.0/bottle-replay.mp4)

Accept your GitHub invitation and sign in to open the download. The MP4 plays in a phone or desktop video player. If you already have a copy of the repo, open **watch.html** in a browser. Both options work without a simulator install.

The left panels show the two cameras on the handheld UMI grippers. The right panel shows the HexFellow robot in MuJoCo. At about **3.2 s** both left jaws contact the bottle body. At **7.1 s** both right jaws touch the cap. Around **20.3 s** the simulated bottle tips. The recording includes the original microphone audio.

## What was replayed

This release contains the complete UMI005 bottle demonstration from November 21, 2026. The offline pipeline flags unreliable pose samples, maps both hands into a shared robot workspace, and converts each pair of jaw angles into open/close requests. It preserves the four measured fingertip forces for interpreting contact. The first 2.91 s of left-hand translation are estimated using camera evidence. The wrist changes come from the recorded orientations, with an estimated tracker-to-grasp offset for each hand.

The simulated bottle is a free-standing approximation of a 16 oz aluminum bottle. Its cap can rotate on a hinge. Threaded removal and calibrated gripping force are outside this simulation. The full run used 1.4 simulation seconds per second of source motion. The MP4 shows both on the same source clock. Median wrist orientation errors were 2.2° left and 1.8° right. The full-speed run stopped near 42 s.

| Open | What you get |
| --- | --- |
| [Placement and dimensions](outputs/HexFellow%20wrist%20replay/placement.json) | Counter height, body and cap geometry, jaw thresholds, wrist alignment, and source links |
| [Filtered full timeline](outputs/Bottle%20motion%20audit/bottle-full-timeline.csv) | Positions, orientations, quality flags, jaw encoders, and fingertip forces |
| [Retargeting and simulation](outputs/HexFellow%20wrist%20replay/replay.py) | Conversion from the UMI timeline to commands for Zi's IK solver and MuJoCo plant |
| [Alignment check](outputs/HexFellow%20wrist%20replay/alignment-check.json) and [run summary](outputs/HexFellow%20wrist%20replay/run.json) | Measured wrist travel, angular and positional errors, bottle tilt, and jaw contacts |
| [Earlier position-only replay](outputs/HexFellow%20bottle%20replay/) | Baseline with the wrists held fixed |
| [Sensor-overlay video](outputs/UMI005%20-%20Bottle%20and%20cap%20-%20force%20on%20each%20fingertip.mp4) | Original demonstration with fingertip-force labels |

## Filter a folder of UMI recordings

**[Full-cohort results: all 1,051 recordings, categorized by quality, task, and device](outputs/full-cohort/README.md)** · [Can each recording be retargeted?](outputs/full-cohort/retargeting.csv) · [Bottle source-quality shortlist](outputs/full-cohort/replay-ready.csv)

**[Team filtering checkpoint, sample clips, and validation instructions](outputs/filtering-checkpoint/README.md)** · [Per-recording results](outputs/filtering-checkpoint/per-recording.csv)

From the repo root, use an environment with Python 3.10+, NumPy, MCAP, and protobuf. The simulator environment also includes these packages.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy 'mcap>=1,<2' 'protobuf>=4,<7'
.venv/bin/python work/bottle-quality/filter_recordings.py ~/Downloads --out ~/umi-filtered
```

Supply a folder, a list of individual chunks, or several inputs. The filter recognizes the original `UMI003/session/chunk/data.mcap` hierarchy and flattened Cloud Console download names. It groups chunks by device and recording, processes one recording at a time, and prints the path to a fresh run directory. Times start at the first available pose in each recording. Missing start or stop markers and gaps between available poses enter the review queue. An unreadable session gets an error entry, other sessions continue, and the command returns a nonzero exit status.

| Output | How to use it |
| --- | --- |
| `summary.json` | Check which sessions loaded and how many hand positions were observed, estimated, or flagged. |
| `per_video.csv` | One row per recording with kept, interpolated, and withheld hand-position sample counts. |
| Per-session `segments.csv` | First and last sample times for each consecutive run of the same label on each hand. Withheld samples are excluded from the replay candidate pending review. Raw measurements remain in the MCAP. |
| `review.csv` | Find the recording, hand, time range, and reason for each unresolved event. Compare it with the original footage. |
| Per-session `poses.csv` | Inspect raw XYZ and wrist orientation, candidate XYZ, and the status at every original timestamp. An unresolved hand sample has blank candidate XYZ. |
| Per-session `timeline.csv` | Use the floor-frame candidates and recorded wrist orientations alongside timestamp-aligned jaw encoders and fingertip forces. Inspect the review queue before using a trajectory for retargeting. A failed transform or sensor join is recorded for review. |
| Per-session `audit.json` | Inspect each decision, the evidence used, the source chunks, and the absolute timestamps for video lookup. |

To find water-bottle sessions in a mixed local folder, install `faster-whisper` in the filter environment and run the offline microphone screening command with a local model. It writes one row per recording and preserves the recognized narration. A mention of twisting a cap can occur in another task, and speech recognition can miss “bottle.” Check candidate and ambiguous sessions against wrist footage or collection logs before counting cohort coverage.

```bash
.venv/bin/python work/bottle-quality/bottle_narration.py ~/Downloads --model /path/to/local-whisper-model --out task-inventory.csv
```

To run audio screening and pose filtering together, point the cohort runner at the local dataset folder or the assigned Cloud Storage prefix. A cloud run requires a signed-in Google Cloud CLI with read access. It stages the raw chunks for one session at a time, records the narration, filters bottle candidates, and lists ambiguous or apparently unrelated sessions for task review. The cohort CSV updates after each recording; rerunning against the same source resumes completed sessions.

```bash
.venv/bin/python work/bottle-quality/screen_cohort.py gs://gradient-umi-gripper-data/C106a --model /path/to/local-whisper-model --out ~/umi-bottle-cohort
```

To apply the pose filter to every recording in a GCS object inventory, use the full-cohort command below. It expects the JSON object list with `name`, `generation`, `size`, and `crc32c` fields. Install `google-crc32c` alongside the filter and speech dependencies. The command reuses the active Cloud SDK account and resumes from completed session folders. The first eight seconds of microphone audio provide a candidate task label when the narration is clear. Otherwise it checks later audio and keeps unclear tasks in the inventory. Every task receives the same full-duration pose filter.

```bash
.venv/bin/python work/bottle-quality/filter_cohort.py /path/to/inventory.json --bucket gradient-umi-gripper-data --model /path/to/local-whisper-model --out ~/umi-all-sessions
```

For a small blinded review, run `python work/bottle-quality/sample_review.py path/to/cohort path/to/new-review` in the video environment with PyAV, Pillow and imageio-ffmpeg installed. The default selects up to two distinct sessions per available category with a fixed seed and renders five seconds from each selection. It also samples uncertain task labels. Share the ZIP with reviewers and keep the separate answer key for comparison. Use the same authorized Cloud SDK configuration for cloud sources.

The filter screens each hand for a repeated position followed by a jump, individual abrupt steps, a one-sample excursion that immediately returns, rotation steps, invalid poses, and timestamp gaps. A position step triggers at 1 cm and 1 m/s. A rapid step on its own stays flagged. A possible repair must have locked, contiguous samples and clean neighbors on both sides. For gaps up to 120 ms the motion measured just before and after must predict the opposite endpoint within 3–7 mm and be locally smooth. A one-sample spike gets a time-weighted straight interpolation. A frozen interval gets a straight 3D path with cubic timing from the neighboring velocities. Longer gaps up to 350 ms require independent image observations consistent with the proposed timing. The filter estimates XYZ only. The MCAPs retain the original sensor streams.

The optional [camera evidence](work/bottle-quality/evidence/) is a saved track of two features first identified in the bottle footage, produced by [the original visual check](work/bottle-quality/visual_check.py). The detector discovers candidate intervals before looking for evidence that overlaps them. Supply other tracks with `--evidence DIRECTORY` using the same file naming and columns. Each track gives the wrist feature's pixel position relative to a reference feature, its timestamp on the MCAP log clock, and a match score. The batch filter does not extract new image tracks. A review entry means the interval needs inspection. These pilot thresholds do not establish physical replay feasibility.

To check repair accuracy on your own batch, run the following from the repo root with the run directory printed above. This injects a brief freeze or a 6 cm single-sample spike into previously observed movement and reports errors against the withheld measurements.

```bash
.venv/bin/python work/bottle-quality/validate_repairs.py ~/umi-filtered/RUN_DIRECTORY
```

## Orbit the saved 3D replay

Clone with the robot assets. The submodule pins [Zi Wang's HexFellow simulator](https://github.com/ZiWang1105/hexfellow-deploy-106/tree/9ba8ea5f0aa7115a9d2f9b905c8a456904f92dd9).

```bash
git clone --recurse-submodules --shallow-submodules https://github.com/maxwellarmstrong/c106a-hexfellow-bottle-replay.git
cd c106a-hexfellow-bottle-replay
python3 -m venv .viewer
.viewer/bin/python -m pip install 'mujoco==3.10.0' numpy
```

On **macOS**, double-click **Open 3D replay.command** inside **outputs → HexFellow wrist replay**, or run the following command. On **Linux** use `.viewer/bin/python` in place of `.viewer/bin/mjpython` with a graphical display.

```bash
.viewer/bin/mjpython "outputs/HexFellow wrist replay/view_sim.py"
```

Drag to orbit, press **Space** to pause, use the **arrow keys** to step one second, and press **R** to restart. This viewer uses the saved MuJoCo joint states and portable scene XML. On Windows, the MP4 and **watch.html** are the simplest options.

## Rerun or change the simulation

Use macOS or Linux with Git, a C++ compiler and `uv`. On macOS install the Xcode Command Line Tools. The setup script creates the simulator environment with Python 3.10, Eigen headers, and the native IK extension. From the repo root run:

```bash
./scripts/setup-simulation.sh
work/hexfellow-deploy-106/.venv/bin/python "outputs/HexFellow wrist replay/replay.py"
```

Edit [placement.json](outputs/HexFellow%20wrist%20replay/placement.json) to move the countertop or adjust the gripper alignment. Rerunning writes new tracking data, measured joint states, and a summary. On a Mac, **Run bottle simulation.command** runs the same workflow. The prepared trajectory in this repo is sufficient for simulation.

To render a **new side-by-side video**, download the [camera and microphone inputs for this recording](https://github.com/maxwellarmstrong/c106a-hexfellow-bottle-replay/releases/download/v1.0.0/bottle-camera-inputs.tar.gz), then run:

```bash
tar -xzf ~/Downloads/bottle-camera-inputs.tar.gz -C work/umi-clip
work/hexfellow-deploy-106/.venv/bin/python "outputs/HexFellow wrist replay/render_video.py"
```

To rebuild the filter results from the lab's original MCAP files, place the two chunks listed in [audit.json](outputs/Bottle%20motion%20audit/audit.json) in Downloads, or set `UMI_MCAP_DIR` to their directory. The extraction and audit code for this recording is included.

```bash
py=work/hexfellow-deploy-106/.venv/bin/python
"$py" work/umi-clip/extract.py "${UMI_MCAP_DIR:-$HOME/Downloads}"/C106a_UMI005_20261121T224016Z_*_data.mcap
"$py" work/bottle-quality/audit.py
"$py" work/bottle-quality/full_task.py
```
