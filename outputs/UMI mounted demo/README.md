# Mounted UMI grippers on the HexFellow

[Watch the bottle replay](open-loop.mp4) · [Watch the clearance rehearsal](clearance/open-loop.mp4) · [Inspect each timestamp](frame-review.csv) · [Look up any class recording](cohort-replay-status.csv)

[Compare the original right fingertips with the adjusted detachable-cap replay](recorded-cap/README.md)

![Both grippers at the bottle](preview.jpg)

This replay uses the entire 71.02-second recording `UMI006_20261121T191133Z`. Its 6,390 paired wrist poses passed the source position filter. The simulated robot uses two seven-joint HexFellow arms and Hunter’s two-actuator UMI tool on each wrist. The bottle stands freely on the table. Both arms, all four jaw hinges, the bottle, and the cap move through MuJoCo dynamics.

**What to show Zi.** At recording time 4.72 s the left tool contacts the bottle. The bottle rises about 70 mm. From 9.24 s onward the right tool makes intermittent contact with the cap. During set-down the bottle tips past 45° at 30.67 s and finishes on its side. The right tool contacts the cap in 140 waypoint intervals, but only one of its two pads registers direct cap contact. The cap has a yaw hinge and no threads. A physical cap removal or a successful complete bottle task remains unverified. The video shows recording time and replay time.

| Check | Result on the nominal fixture |
| --- | --- |
| Single table marker in rendered HexFellow head image | ID 23. Estimated optical depth 0.737 m. Tag position error 4.31 mm and orientation error 0.26° against the known simulated pose. |
| Wrist IK for the full recording | All 1,777 paired targets within 1.31 mm and 1.19° of the requested fixed tool frames. |
| Timing | Four intervals exceeded the arm/jaw reference speed bounds and 17 poses exceeded the discrete arm acceleration screen at original speed. Local retiming preserved every waypoint and extended replay to 73.22 s. All commanded angle, speed and acceleration checks then passed. |
| Dynamic tracking | 194 paired waypoints exceeded 10 mm or 8° on at least one wrist. The 95th-percentile position errors were 13.35 mm left and 5.87 mm right. |
| Collision and joint checks | Every 0.5 ms physics step was checked for penetrating geometry pairs during replay. No arm/table or cross-tool collision flags on the nominal fixture. Sampled joint states stayed within the configured speed screen and the 0.5° joint-limit tolerance. |
| Real hardware | Pending measured registration, tool alignment, jaw calibration and Zi’s working hardware interface. No motor commands were sent. |

The measured fingertip forces help identify contact. The replay sends position references for both shear and opening. It performs a single camera registration before motion. During replay the joint servos track precomputed commands, with no camera corrections or force-based replanning. The simulator starts the arms in the first solved posture. Approaching that posture from the robot’s actual starting joints is a separate lab operation.

In 11 simulated placements of the same bottle, the recording time at which it tipped past 45° ranged from 4.92 to 68.54 s. All eleven finished on their side. Moving the initial bottle center 10 mm along the negative tag Y axis delayed tipping to the final set-down. The nominal video uses the original fixture location. [Placement sensitivity](placement-sensitivity.csv)

**First rehearsal with Zi.** With the bottle parked 30 cm forward and 18 cm sideways, both arms replayed all the same spatial targets and jaw positions at half speed in simulation. All 1,777 paired waypoints passed the motion checks. The largest wrist position errors were 7.51 mm left and 7.64 mm right. The tools made no contact. The clip runs for 146.43 s. See the [clearance metrics](clearance/feasibility.json) and its [simulation-only position references](clearance/sim-commands.csv).

## Reproduce locally

From the team repository, fetch this branch and its pinned robot resources. Download the `mujoco` folder from Hunter’s Drive. It should contain `umi_gripper.xml`, `umi_gripper_right.xml`, and a sibling `meshes/` directory with 198 STL files. [Hunter’s actuated UMI files](https://drive.google.com/drive/folders/13xsVrGMEbWeuIPLTfHpLCHHojfH_Mas2)

```bash
git fetch origin
git switch dec1-umi-demo
git submodule update --init --recursive
python3.10 -m venv .venv-umi
.venv-umi/bin/python -m pip install mujoco==3.10.0 numpy==1.26.4 scipy==1.15.3 opencv-python-headless==4.11.0.86 PyYAML==6.0.4 imageio-ffmpeg==0.6.0
export HUNTER_DIR="$HOME/Downloads/mujoco"
.venv-umi/bin/python work/umi-demo/replay.py --hunter-dir "$HUNTER_DIR" --out /tmp/umi-bottle-run
.venv-umi/bin/python work/umi-demo/render.py --hunter-dir "$HUNTER_DIR" --run /tmp/umi-bottle-run
```

The saved nominal and clearance videos above used the original hinged cap. Add `--cap-model hinged` to reproduce them. New runs default to a detachable cap. A passive guide raises it as it turns counterclockwise relative to the neck. When it reaches the chosen number of turns, the cap can lift, fall and collide independently. The defaults of one turn and 3 mm travel per turn are simulation assumptions. Enter measured values with `--cap-turns` and `--cap-lead-mm`. The cap stays free after release. The run reports the first release time, turns achieved and cap-to-seat distance in `feasibility.json` and `frame-review.csv`.

Watch the [scripted cap removal](scripted-cap/cap-removal.mp4) or inspect its [physics results](scripted-cap/result.json). To reproduce it with two UMI grippers, run the following command. It uses a separate scripted grasp and four counterclockwise wrist strokes. The bottle is free to move, the left gripper holds it, and the right lifts the cap after it comes off the screw guide. The script writes `cap-removal.mp4`, `cap-clear.jpg` and `result.json`.

```bash
.venv-umi/bin/python work/umi-demo/cap_removal_demo.py --hunter-dir "$HUNTER_DIR" --out /tmp/umi-cap-removal
```

New detachable-cap runs model the cylindrical neck separately from the bottle shoulder. This removes a 2.9 mm initial overlap between the old convex bottle hull and the cap. Each saved run fixture selects the matching collision geometry for rendering.

To test tabletop calibration, repeat the same command in a fresh output directory with `--fixture-height-offset-mm -5`. This lowers the table and the initial bottle together by 5 mm after planning. Compare the two `sim-commands.csv` files to verify the input motion is identical. Rendering automatically reads each run’s saved fixture.

For the full clearance rehearsal, add `--clearance-rehearsal` to the replay command and choose a new output directory.

Open `/tmp/umi-bottle-run/open-loop.mp4`. Choose a fresh output directory for each run. A working OpenGL backend is required to capture the simulated camera. The checked-in MP4 plays without installing anything. The compressed input timeline is included. Its three source MCAPs and generation numbers are recorded in the [session metadata](../full-cohort/sessions/UMI006/UMI006_20261121T191133Z/screen.json).

## Use the camera and table at 2 PM

1. With Zi, identify the stationary arm base and current lift height. Measure the tag dictionary, ID, and black-square edge in metres. Measure the bottle footprint relative to the tag center and orientation. A single tabletop marker locates the table frame. The bottle and cap still need their own location within that frame.
2. Copy [lab-camera-template.json](lab-camera-template.json) to `/tmp/lab-camera.json` and fill its fields. `T_base_camera_optical` maps the ZED left optical coordinates (right, down, forward) into the robot base at capture time. An alternative is to supply `T_base_mount` and `T_mount_from_camera` as separate 4×4 matrices. Zi’s stored head calibration supplies the second matrix. Use current lift/head feedback for the first. Keep the rig stationary for capture and replay.
3. On the lab workstation, use the interpreter with OpenCV and the ZED SDK. Enter the measured serial and run the following read-only capture. It saves the rectified image, SDK intrinsics, timestamp, and estimated tag pose. To process a saved frame instead, use `--image left.png` and include the matching `K`, `distortion`, and `image_size_px` in the JSON. Compare the estimated table height and one known point on the table against independent measurements.

```bash
python work/umi-demo/table_tag.py --zed-serial "$ZED_SERIAL" \
  --calibration /tmp/lab-camera.json --out /tmp/lab-tag.json
```

4. Copy [fixture.json](fixture.json) to `/tmp/lab-fixture.json`. Set the marker fields, measured lift, bottle-center offset, hand-tracker-to-tool transforms, encoder zeros/signs and reference poses for the setup. Regenerate the complete simulation with the measured registration. Review the pad contacts, first joint pose, motion flags, and set-down.

```bash
.venv-umi/bin/python work/umi-demo/replay.py --hunter-dir "$HUNTER_DIR" \
  --fixture /tmp/lab-fixture.json --registration /tmp/lab-tag.json --out /tmp/umi-lab-layout
.venv-umi/bin/python work/umi-demo/render.py --hunter-dir "$HUNTER_DIR" --fixture /tmp/lab-fixture.json --run /tmp/umi-lab-layout
```

5. Ask Zi which lab driver commands the two Feetech STS3250 motors per hand, which IDs/zero/sign/limits it uses, and which runner accepts synchronized arm and gripper references. The upstream lab config currently sets both grippers to `null`. The simulation CSV uses joint-space radians, including two hinge targets per hand. Zi’s documented interactive IK command opens the interactive controller. It does not import this CSV. Run his file-only preflight on the lab workstation, check a stationary start and gripper readback, then use the lab’s supported runner for a low-speed clearance rehearsal with Zi at the stop. On Maxwell’s Mac the file-only preflight reported that the hardware SDK and the ZED interpreter were unavailable and confirmed that it opened zero devices. The nominal contact trajectory in this folder still fails the bottle set-down. [Zi’s lab configuration](https://github.com/ZiWang1105/hexfellow-deploy-106/blob/1195136916bf7b11be0c14a8e9803e5aeeaadc9f/configs/hardware/lab_robot/desktop.yaml) · [Upstream preflight](https://github.com/ZiWang1105/hexfellow-deploy-106/blob/1195136916bf7b11be0c14a8e9803e5aeeaadc9f/README.md#real-robot)

## What the filter and alignment do

The cohort filter checks the recorded XYZ wrist positions in the floor frame. It preserves accepted observations, interpolates supported short interruptions, and withholds unresolved intervals. This replay consumes the reported wrist positions, original quaternions, and four jaw encoder angles. It applies a common floor-to-table placement for both hands and preserves each wrist’s relative rotations. The first 11.6 ms have no joined encoder measurements and use the first available sample for each hand. Unresolved position gaps or larger encoder gaps stop the conversion.

We estimated the tracker-to-grasp offsets for this recording by fitting a common point where the left hand holding an upright bottle and the right hand on its cap would meet. Both fingers on both hands had to register load. The first interval used 135 subsampled pose pairs during recording seconds 9–24.5. The median residual fell from 79.2 mm to 7.5 mm. In a second interval from 42–61.5 s the median remained **29.3 mm**. Both intervals come from this recording. The estimate depends on identifying the correct object contacts and does not establish physical fingertip accuracy. Reproduce the fit with [fit_offsets.py](../../work/umi-demo/fit_offsets.py) and inspect [the residuals](offset-fit.json).

Hunter’s mounting transform attaches each model to HexFellow link 7. IK tracks the gripper’s `tcp_fixed` frame. MuJoCo also logs the moving `tcp` site as the jaws shear, and detects contact using the actual pad collision geometry. The fixed TCP target is not a measured fingertip location. The encoder-to-opening/shear conversion and pose at the reference time are estimates to confirm with Zi. [Fixture and assumptions](fixture.json) · [Frame-level review](frame-review.csv) · [Simulation metrics](feasibility.json) · [Precomputed simulation references](sim-commands.csv)

## Cohort coverage

The pinned GCS inventory contains 3,139 MCAPs totaling 180.15 GB (167.78 GiB) across 1,051 recordings. All 1,051 have a result. The team’s ledger records 1,049 verified pose exports and two input failures from chunks without tracking poses. Thirteen successfully filtered sessions lack a joined sensor timeline. Only the recording on this page has a mounted-gripper feasibility run in this branch. Other sessions need usable poses, jaw measurements and a defensible placement for their task before replay.

The existing [bucket runner](../../work/bottle-quality/filter_cohort.py) checks object generations, fetches recording chunks, and runs the filter on the machine executing the command. It can resume from saved outputs. The [cohort report](../full-cohort/README.md) and [Kenny’s clip review](../filtering-checkpoint/review.csv) are included on this branch. [Per-recording robot and source status](cohort-replay-status.csv)

To rebuild just one recording from the bucket, use the [filter environment](../filtering-checkpoint/README.md#run-from-the-checkpoint) with an account that can read the class bucket. The following command fetches only that session’s generation-pinned chunks, checks their CRC32C, reruns the pose filter, and checks its decisions against the published audit and segments. It reuses the existing speech label and removes its temporary MCAPs. The recovery command reproduced the published audit and segments from a local checksum-matched UMI003 recording containing 530 pose pairs. The Mac’s GCS token needed reauthentication for a fresh remote read during this check.

```bash
.venv/bin/python work/bottle-quality/restore_session.py UMI006_20261121T191133Z --out /tmp/restored-umi
```

To update the status table after another simulation, pass its run with an additional `--run`.

```bash
python work/umi-demo/cohort_status.py --recordings outputs/full-cohort/recordings.csv \
  --run 'outputs/UMI mounted demo' --run 'outputs/UMI mounted demo/clearance' --out /tmp/cohort-replay-status.csv
```
