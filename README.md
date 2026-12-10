# Hexfellow bottle cap: UMI demonstrations to a two-arm unscrew

**A Hexfellow Maver X4 unscrews (and screws back on) a water-bottle cap, driven by
filtered and retargeted UMI handheld-gripper demonstrations: left hand holds the bottle,
right hand twists the cap.** The team filtered all 1,051 class UMI recordings,
replayed the bottle demos on the Hexfellow in MuJoCo through the robot's own deploy
stack, and drives the real robot from a Mac over Ethernet. As of 12/8 a recorded
bottle session replays on the real robot in free air. The repo also holds the
data-cleaning and retargeting pipeline that came out of the project brief.

EECS/ME C106A Final Project, Fall 2026: Sanjay Sundaram, Maxwell Armstrong, Kenny Lineker.
Industry track: Gradient Robotics × Haoru (Sastry Group), Project 3, "Kinematics filtering
and retargeting for a UMI dataset". Demos 12/10–12/11, website due 12/18.

- [`PLAN.md`](PLAN.md): remaining work to the demo and website, owners, risks.
- [`REPORT.md`](REPORT.md): results so far, every assumption, limitations, how to reproduce.

## Map of the repo

| Part | What it is | Start here |
|---|---|---|
| **Data pipeline** `trajlaunder/` | Gates, repair, retargeting and a manifest for UMI-style demos (synthetic cap-unscrew demos plus real GenRobot recordings). Also the sim cap task: bottle geometry, Hexfellow sim harness, reachability, head-camera perception, two-hand unscrew planner. | `run_pipeline.py`, `run_real.py`, `run_bottle_task.py`, `tests/` |
| **Sim and replay** [`bottle-replay/`](bottle-replay/README.md) | UMI recording filter run on all 1,051 C106a recordings, per-clip feasibility, MuJoCo replays of the UMI005/UMI006 bottle demos on the Hexfellow with mounted UMI grippers, threaded detachable-cap sim, driver-bridge rehearsal, the 12/1 presentation. | [Cohort report](bottle-replay/outputs/full-cohort/README.md) · [Mounted demo](bottle-replay/outputs/UMI%20mounted%20demo/README.md) |
| **Real robot** [`robot/`](robot/README.md) | `maver-mac`: runs the unmodified deploy stack on macOS to drive the real Maver X4 over Ethernet; UMI gripper driver (grip mode, load cells); open-loop UMI replay; bottle-anchored retargeting (in progress). | [maver-mac guide](robot/maver-mac/README.md) · `robot/to_do_list_2.md` |
| **Deploy stack** (submodule) | [hexfellow-deploy-106](https://github.com/ZiWang1105/hexfellow-deploy-106) at `1195136`, used unmodified: Pink IK, MIT joint servo, MuJoCo plant, hardware backend. | `robot/hexfellow-deploy-106`, `bottle-replay/work/hexfellow-deploy-106` |

### `trajlaunder/` modules

| Module | Role |
|---|---|
| `episode.py`, `gates.py`, `repair.py`, `retarget.py`, `pipeline.py`, `se3.py`, `robot.py` | The cleaning pipeline: canonical episode, 14 gates, repair (despike, SE(3) RTS smoothing, gap split, retiming), retargeting, ACCEPT/REPAIRED/REJECT with reason codes |
| `synth.py` | Synthetic cap-unscrew demos with labelled injected faults (ground truth for the gates) |
| `genrobot.py` | Loader for real GenRobot MCAP recordings |
| `bottle.py` | Bottle geometry, one source of truth for demos, planner and sim (dimensions from the UMI005/UMI006 bottle) |
| `hexsim.py` | Hexfellow sim through the unmodified deploy stack (Pink IK → MIT joint servo → MuJoCo), bottle and threaded-cap scene |
| `hexreach.py` | Reachability and collision checks on the deploy repo's own robot model |
| `perception.py` | Head-camera ArUco → bottle pose, depth → cap height |
| `bottle_task.py` | Plan and execute the two-hand unscrew: left holds the body, right ratchets the cap within the ±45° last-wrist-joint limit |

Scripts: `run_pipeline.py` (clean a corpus), `run_real.py` (GenRobot recordings),
`run_bottle_task.py` (sim cap task → `results/bottle_task/`), `view_bottle.py` (live 3D),
`run_perception_eval.py` (perception accuracy study). The bottle-task modules are being
written now; see `PLAN.md`.

The Jenga version of the project (block-push benchmark, risk ranking, Jenga sim) is
preserved at git tag `jenga-final` and is not part of the current work.

## Setup

```bash
git clone --recurse-submodules <this repo>        # or, in an existing clone:
git submodule update --init
```

**Pipeline only** (pure NumPy/SciPy/MuJoCo, Python 3.13):

```bash
python3.13 -m venv .venv
.venv/bin/pip install numpy scipy mujoco imageio imageio-ffmpeg pandas pyarrow pytest pillow matplotlib mcap mcap-protobuf-support
source env.sh
```

**Hexfellow sim** (`trajlaunder/hexsim.py` and friends) runs in the deploy repo's own
environment (Python 3.10, Pinocchio, Pink, MuJoCo). The scripts look for the deploy repo at
`external/hexfellow-deploy-106` (git-ignored). Clone it there, or point it at the submodule:

```bash
ln -s ../robot/hexfellow-deploy-106 external/hexfellow-deploy-106   # or: git clone https://github.com/ZiWang1105/hexfellow-deploy-106 external/hexfellow-deploy-106
(cd external/hexfellow-deploy-106 && ./scripts/setup_sim.sh)
# macOS, if the native build can't find Eigen:
external/hexfellow-deploy-106/.venv/bin/python -m pip install cmeel-eigen   # then re-run setup_sim.sh
external/hexfellow-deploy-106/.venv/bin/python -m pip install pandas pyarrow imageio mcap mcap-protobuf-support
```

**bottle-replay**: `bottle-replay/scripts/setup-simulation.sh`; the mounted-gripper replays
also need Hunter's UMI gripper MuJoCo files (see the
[mounted demo README](bottle-replay/outputs/UMI%20mounted%20demo/README.md#reproduce-locally)).

**Real robot** (Apple Silicon Mac): `cd robot/maver-mac && bash setup-macos.sh`, then follow
the [maver-mac guide](robot/maver-mac/README.md). Run everything in `sim` first; the physical
E-stop is the only emergency stop.

## Main commands

```bash
# Pipeline
source env.sh
python -m pytest tests -q
python run_pipeline.py --n 240          # -> results/cleaned_dataset/, manifest.parquet, corpus_report.txt
python run_real.py --download 4         # real GenRobot recordings -> results/real_data_report.txt

# Hexfellow sim cap task (deploy venv)
PY=external/hexfellow-deploy-106/.venv/bin/python
$PY -m pytest tests -q -p no:cacheprovider
$PY run_bottle_task.py                  # -> results/bottle_task/
external/hexfellow-deploy-106/.venv/bin/mjpython view_bottle.py   # live 3D (macOS needs mjpython)

# bottle-replay (from bottle-replay/)
work/hexfellow-deploy-106/.venv/bin/python "outputs/HexFellow wrist replay/replay.py"

# Real robot (from robot/maver-mac/)
.venv/bin/maver-mac sim api
.venv/bin/maver-mac preflight -i en5
.venv/bin/python scripts/replay_umi.py prepare /path/to/session    # offline, before any session
```

## Status as of 2026-12-09

**Works on hardware.** UMI005 session 2 ("Open bottles") replays on the real Maver X4 in free
air, open loop, 10× slower than recorded: arms for the full 10.8 min, arms and UMI grippers
for the first 3 min, with no fault; arms within about 1–2 cm of the recorded motion and
grippers within about 1° (`robot/to_do_list_2.md`). No bottle yet.

**Works in sim.** Bottle demos replay on the Hexfellow with mounted UMI grippers through the
deploy controller; a scripted two-gripper run removes a threaded detachable cap with the
bottle held upright; the cohort filter and clip screen cover all 1,051 recordings
(`REPORT.md` Part A).

**Next.** On the robot: gripper direction and UMI tip point, load-cell calibration and grip
mode, bottle-anchored replay, table guard and reach check, then hold → twist → full
open-and-close on a real bottle. In sim: the planned two-hand unscrew through the deploy
stack (`results/bottle_task/`, pending). See `PLAN.md`.
