# HexFellow arm and UMI gripper bridge

The same replay timestamp selects the targets for both arms and both grippers. Zi’s controller owns the arms. Raj’s driver owns the UMI fingers. The rehearsal uses recording `UMI006_20261121T191133Z`. [Waypoint audit and rehearsal results](../../outputs/UMI%20driver%20bridge/README.md)

## Rehearse with the supplied ZIP

From the team repo root, use the Python environment installed by Zi’s simulator setup. Each run needs a new output directory. The ZIP stays local.

```sh
git submodule update --init work/hexfellow-deploy-106
export PYTHONPATH="$PWD/work/hexfellow-deploy-106/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work/hexfellow-deploy-106/.venv/bin/python work/umi-bridge/rehearse.py \
  --driver-zip "$HOME/Downloads/umi_gripper_driver.zip" \
  --seconds 72 --out runs/umi-bridge-bottle
```

Use `--seconds 0` to check every waypoint without starting the software boards. The default is a two-second rehearsal plus the full waypoint check. Installing `mcap==1.6.0` in the simulator environment enables a combined sensor log. Raj’s per-board logs are always local during rehearsal. [Zi’s simulator setup](../hexfellow-deploy-106/README.md#quick-start-simulation)

Open `waypoints.csv` for both clocks, left/right opening and shear, range or contact-floor flags, and intervals above the configured finger speed. `report.json` gives totals and the hash of the commands. A stopped rehearsal records its reason there.

## What the bridge sends

1. Forward kinematics turns the 14 named joint targets into two poses at the TCP frames configured in Zi’s controller. This avoids applying the handheld tool offset twice. Zi’s IK can choose a different joint configuration for the same poses.
2. Each hand’s two CAD joint angles are converted from radians to degrees. For CAD angles `a` and `b`, opening is `45.60 + (a - b)/2` and shear is `(a + b)/2`. This inverts the convention in the team’s retargeter. Raj’s mounting file assigns each board to a hand and applies its shear sign. [Retargeting code](../umi-demo/retarget.py)
3. On each update Zi receives leased arm targets. Raj receives left opening, left shear, right opening and right shear in degrees. The driver supplies fingertip force as feedback.
4. A fault, lost acknowledgement or stale feedback stops the replay. The bridge requests arm HOLD and asks Raj’s driver to release both grippers. The driver’s handoff says a lost USB connection or killed process can leave a servo energized until the lab cuts gripper power.

## Connect the lab session

Call `play_on_session` from the lab program that owns both drivers. Pass Zi’s runtime topics and the ready pair from Raj’s `open_grippers`. The function waits for Zi to acknowledge each arm request before sending that waypoint’s jaw command. The arm and USB transports have independent latency.

```python
from lab_session import play_on_session
from henry_policy.deploy.umi_gripper import safety

play_on_session(
    run=registered_replay_directory,
    topics=zi_topics,
    grippers=ready_umi_grippers,
    driver_safety=safety,
    kinematics=kinematics_for_the_active_robot_urdf_and_assembly,
    stopping=operator_stop_requested,
)
```

Make `work/umi-bridge` importable in that program. Use a session where the replay owns the arm requests, Zi’s leased TCP control is enabled, and both stock gripper channels are absent. The lab program retains its normal preflight, motor startup, mounted board mapping, force zeroing and shutdown. The bridge checks measured table registration, the full motion review, and the mounted driver’s angle and rate limits. At entry it checks the measured arms within 0.05 rad, lift within 10 mm and jaws within 2° of the starting waypoint.

To check the registration and motion-review files without opening hardware, use the same Python environment to run `python work/umi-bridge/lab_session.py "outputs/Recorded cap alignment/late-mid"`.

The bundled bottle trajectory uses simulated table registration and has unresolved table contact. It is rejected for physical playback. Physical mount signs, stop behavior, timing and tracking still need a supervised check on the actual machine.
