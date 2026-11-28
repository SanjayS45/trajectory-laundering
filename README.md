# Trajectory Laundering

**Kinematic filtering and retargeting of UMI demonstrations, validated on robotic Jenga.**
EECS/ME C106A Final Project, Fall 2026: Sanjay Sundaram, Maxwell Armstrong, Kenny Lineker.
Industry track: Gradient Robotics × Haoru (Sastry Group), Project 3.

The pipeline takes noisy handheld UMI demonstrations and turns them into joint
trajectories a real arm can execute safely. Then it proves what each stage is worth by
replaying the demos against a physically simulated Jenga tower, where a bad trajectory
doesn't just score poorly, it knocks the tower over.

See `PLAN.md` for the project plan and `REPORT.md` for results and the full assumption log.

## Quick start

```bash
python3.13 -m venv .venv
.venv/bin/pip install numpy scipy mujoco imageio imageio-ffmpeg pandas pyarrow pytest pillow matplotlib mcap mcap-protobuf-support

.venv/bin/python -m pytest tests -q          # 56 tests, all should pass
.venv/bin/python run_ablation.py --k 6       # the reported benchmark (~11 min on 8 cores)
.venv/bin/python run_pipeline.py --n 240     # clean a corpus -> results/cleaned_dataset/
.venv/bin/python make_media.py               # risk-ranking experiment + videos
.venv/bin/python make_figures.py             # charts from the benchmark results
```

Results land in `results/`, videos in `media/`.

## Pipeline

```
 UMI episode
     │
 [0] INGEST     episode.py   normalize schema, resample, unify frames
 [1] GATE       gates.py     causality · continuity · smoothness · speed · gripper
 [2] REPAIR     repair.py    despike · SE(3) RTS smoothing · gap fill/split · TOPP retiming
 [3] RETARGET   retarget.py  task-frame anchoring · branch search · tool-roll relaxation
 [4] EMIT       pipeline.py  ACCEPT / REPAIRED / REJECT + manifest row with reason codes
 [5] VALIDATE   simulate.py  MuJoCo replay against a free-body Jenga tower
```

| Module | Role |
|---|---|
| `se3.py` | SO(3)/SE(3) exp/log, SLERP, geodesic metrics. Rotations are never filtered componentwise. |
| `robot.py` | UR5-class 6R arm: FK, geometric Jacobian, DLS IK, manipulability, floor/obstacle clearance. **Single source of truth** for kinematics. |
| `tower.py` | Jenga geometry, grasp poses, risk ranking. **Single source of truth** for the tower. |
| `scene.py` | Generates the MuJoCo XML from `robot.py` + `tower.py`. Nothing is hand-transcribed. |
| `synth.py` | Synthetic UMI demos with **labelled** injected faults: the ground truth the gates are validated against. |
| `ablation.py` | Four-condition benchmark: raw / filtered / full / full + online abort. |

## Swapping the robot

The arm is defined by one tuple of links in `robot.py` (`UR5_LINKS`) plus the tool transform.
To retarget to the Hexfellow, replace them with its URDF parameters: FK, Jacobian, IK, the
collision model and the MuJoCo scene are all derived from that tuple. `tests/test_scene.py`
then verifies the simulator agrees with the solver.

## Using real GenRobot data

The dataset in the project brief (`10Kh-RealOmin-OpenData`) is no longer public: it was
removed from GenRobot's HuggingFace listing in late November 2026. Two of their datasets are
public and **ungated**, needing no account:

```bash
.venv/bin/pip install mcap mcap-protobuf-support
.venv/bin/python run_real.py --download 4    # fetch 4 Gen-EgoData recordings (~95 MB each)
.venv/bin/python run_real.py                 # process everything in data/genrobot/
```

`trajlaunder/genrobot.py` decodes the MCAP files (Foxglove protobuf; pose stream
`/robot0/vio/eef_pose` at ~30 Hz). Those recordings have no gripper channel and no object
frame; both are handled. The per-rig tool-frame correction in `RIG_TOOL_CORRECTION` is
inferred from data, so confirm it against GenRobot's calibration. For larger scale,
`Gen-HumanEgo` (1,800+ h) is gated: accept its terms, then `huggingface-cli login`.
Stream it: fetch a shard, process, write the manifest row, delete the shard.
