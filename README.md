# Hexfellow Jenga: retargeted demonstrations, sim-to-real

**A Hexfellow Maver X4 extracts a Jenga block and stacks it on top, driven by a retargeted
demonstration, simulated through the robot's real control stack so it can run on hardware
nearly first try.**
EECS/ME C106A Final Project, Fall 2026: Sanjay Sundaram, Maxwell Armstrong, Kenny Lineker.
Industry track: Gradient Robotics × Haoru (Sastry Group), Project 3.

- `REPORT.md`: results, every assumption, and the hardware checklist.
- `PLAN.md`: plan and schedule.

## What runs

```
 jenga-v2 demo (SO-100 teleop, 61 episodes)        head camera (ZED, rendered)
         │  so100.py: FK, find the push, its knee          │  perception.py: ArUco -> tower pose,
         ▼                                                 ▼                depth -> tower height
 push_profile: segment, RTS-smooth, monotone,      T_tower (the controller never sees sim state)
 scale to depth, clip lateral, retime                      │
         └───────────────────────┬─────────────────────────┘
                                 ▼
 make_plan (jenga_task.py): poses in the tower frame; orientations chosen by the
   Hexfellow's own IK model with joint-limit margin AND collision clearance (hexreach.py)
                                 ▼
 run_task: probe a slot (push 20 mm, watch the layers above in depth); if tight,
   back out and try the next; else push, grasp, pull, lift, stack
   free-space moves: joint-space routes, collision-checked on the scene's MuJoCo
   geometry, then dry-run through the deploy IK before anything is sent
                                 ▼
 hexfellow-deploy-106 stack, unmodified: UMIPinkIK (Pink QP) -> MIT joint servo ->
   MuJoCo plant, controller profile umi_pink_real (the hardware profile)
```

| Module | Role |
|---|---|
| `trajlaunder/hexsim.py` | Harness around the deploy repo's `SimulationPlant`: table, 12-layer free-body tower, ArUco marker, poker, domain randomization (`WorldParams`, `RobotParams`) |
| `trajlaunder/hexreach.py` | Reachability on the deploy IK's own Pinocchio model; `KinematicSim` (fast rehearsal through the deploy IK); `CollisionChecker` |
| `trajlaunder/jenga_task.py` | Task config, planner, executor, scoring |
| `trajlaunder/so100.py` | jenga-v2 loader and push segmentation |
| `trajlaunder/perception.py` | Marker detection, camera pose from joint state, tower pose |
| `run_hex_montecarlo.py` | Randomized worlds through the full pipeline → `results/hexfellow_mc/` |
| `view_hex.py` | Watch it live in 3D |
| UR5 modules (`robot.py`, `gates.py`, `repair.py`, `retarget.py`, …) | The earlier data-cleaning study (REPORT part B) |

## Setup

The Hexfellow work runs in the deploy repo's own environment (Python 3.10, Pinocchio, Pink,
MuJoCo). The repo is cloned into `external/` and is git-ignored; we never modify it.

```bash
git clone https://github.com/ZiWang1105/hexfellow-deploy-106 external/hexfellow-deploy-106
cd external/hexfellow-deploy-106 && ./scripts/setup_sim.sh && cd -
# macOS: if the native build can't find Eigen:
#   external/hexfellow-deploy-106/.venv/bin/python -m pip install cmeel-eigen  && re-run setup_sim.sh
external/hexfellow-deploy-106/.venv/bin/python -m pip install pandas pyarrow imageio mcap mcap-protobuf-support

PY=external/hexfellow-deploy-106/.venv/bin/python
$PY run_jenga_v2.py                     # fetches jenga-v2 (tabular only, no video) into data/jenga_v2 if missing
```

## Run

```bash
PY=external/hexfellow-deploy-106/.venv/bin/python
$PY -m pytest tests -q -p no:cacheprovider          # every suite, including test_hexfellow.py
external/hexfellow-deploy-106/.venv/bin/mjpython view_hex.py   # live 3D (macOS needs mjpython)
$PY run_hex_montecarlo.py --n 56 --workers 7        # robustness across randomized worlds
$PY run_perception_eval.py                          # tower-localization accuracy study
```

One full episode (about 80 s of robot time) takes 3–6 minutes of wall time.

## The physical setup this simulates

| | |
|---|---|
| Robot | Hexfellow Maver X4, base parked, lift 0.30 m, both GP80 grippers |
| Start | Deploy repo's carry posture (`configs/hardware/keyboard_carry_pose.yaml`), taken **before** driving up to the table |
| Table | Top at 0.75 m, near edge 0.35 m in front of the base |
| Tower | 12 layers, centre **0.40 m** straight ahead, layer 0 blocks along x; real blocks vary in thickness (modelled σ 0.15 mm) |
| Marker | ArUco DICT_4X4_50 id 7, 60 mm, centre at (+0.05, +0.11) m in the tower frame |
| Poker | ~8 mm square rod, 100 mm reach, held **across** the left jaws (along tool x) |
| Target | Layer 8: centre slot, else slot 0. **Probed** 20 mm (head-camera depth: did the layers above move?), pushed 36 mm, gripped 26 mm beyond the face with level jaws, pulled 55 mm, placed on top |
