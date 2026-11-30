# HexFellow bottle replay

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
