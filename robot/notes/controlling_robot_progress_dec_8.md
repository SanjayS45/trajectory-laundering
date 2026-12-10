# Doing replay from UMI005's 20261121T223458Z

This note adapts a 2026-12-08 test on one Maver X4 with UMI grippers 003L and 003R. Results and hardware settings may differ on another robot. The current replay is **open loop, with empty jaws**: it does not locate or grasp a bottle, avoid a table, or use force feedback. See the [research plan](../to_do_list_2.md) for unfinished work.

Read the [setup and safety guide](../maver-mac/README.md) first. Set up the Apple Silicon Mac, run the simulator, and check the robot and gripper configuration for your hardware. The physical E-stop must be accessible throughout real motion. Verify how it affects the grippers on your setup.

## Prepare the recording (no robot motion)

The original UMI005 recording is not included in this repository. Obtain a compatible session folder containing the recording chunks. In Terminal, from the repository root:

```bash
cd maver-mac
uv pip install --python .venv/bin/python '.[replay]'
```

Replace the quoted path below with the path to your session folder. Run this before starting a robot session; preparation can load the Mac heavily.

```bash
.venv/bin/python scripts/replay_umi.py prepare /path/to/recording/session --out runs/replay_prepared
.venv/bin/python scripts/replay_umi.py report runs/replay_prepared/trajectory.npz --duration 18
```

The trajectory and report are saved in `runs/replay_prepared/`. The duration is measured in **recording seconds**; the default replay is ten times slower. Review the report and planned motion before using hardware. See `scripts/replay_umi.py --help` for options.

## Check the robot

Plug in the Mac, turn off Low Power Mode, connect the robot's Ethernet and gripper USB connections, clear the working area, and keep the physical E-stop accessible. Identify the Ethernet interface:

```bash
networksetup -listallhardwareports
```

In the commands below, replace `en13` with your adapter's `Device` name. From `maver-mac`, check the system:

```bash
.venv/bin/maver-mac preflight -i en13
.venv/bin/maver-mac monitor -i en13 --seconds 10
```

Resolve failures before continuing. Check the guide for details. The replay maps its left and right recordings to the specific grippers 003L and 003R; verify those identities and mounting before connecting yours.

## Start a free-air replay

The current script requires a running robot API session **before** starting an arms replay. It reads the current session immediately; it does not wait for a later session. Do not run heavy preparation or other heavy programs during the session.

In Terminal 1, from `maver-mac`, start the robot session without a lift target:

```bash
.venv/bin/maver-mac robot api -i en13 --execute --confirm-onsite-ready
```

Read the checklist and type `ready` only when every item is true. Once the robot is holding still and the session is ready, open Terminal 2. Change the first command to the location of your clone:

```bash
cd /path/to/hexfellow_on_mac/maver-mac
.venv/bin/python scripts/replay_umi.py run runs/replay_prepared/trajectory.npz --jaws-empty --duration 18 --confirm-onsite-ready
```

The command checks the session, prints planned arm bounds and a checklist, then asks for `ready`. Gripper startup can move the fingers; keep both jaws empty and the workspace clear. Eighteen recording seconds take approximately three minutes at the default slowdown. Remove `--duration 18` to replay the full trajectory only after the short test has been reviewed and approved onsite.

Press Ctrl-C in Terminal 2 to stop the replay; the script requests arm hold and opens and disables the grippers. Use the physical E-stop for an emergency. When finished, stop the still-running robot session with Ctrl-C in Terminal 1. The replay prints its log directory; inspect its `final.json` for the result. Logs and prepared trajectories in `runs/` are local and not uploaded to Git.
