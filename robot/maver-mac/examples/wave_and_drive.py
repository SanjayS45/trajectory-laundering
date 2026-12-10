"""Example: a short scripted motion through the maver-mac Python API.

1. In one terminal, start a session in api mode:
       .venv/bin/maver-mac sim api          (simulator — always try here first)
2. In a second terminal, run this script:
       .venv/bin/python examples/wave_and_drive.py

The script finds the running session by itself (runs/current_session.json).
If the script stops or crashes, the robot holds still: every base command is a
0.2 s "lease" that expires on its own, and arm targets are only small steps.
"""
from maver_mac.api import MaverClient

robot = MaverClient()
robot.wait_until_running()
print("Right hand starts at", robot.tcp("right")["position_m"])

# Raise the right hand 5 cm and lower it again, three times.
for _ in range(3):
    robot.move_by("right", dz=+0.05)
    robot.move_by("right", dz=-0.05)

# Remember where the left hand is, move it, then go back to the remembered pose.
home = robot.record_waypoint()
robot.move_by("left", dy=+0.04)
robot.run_waypoints([home])

# Drive forward slowly for 1 second, then turn on the spot for 1 second.
robot.drive(vx=0.1, seconds=1.0)
robot.drive(wz=0.15, seconds=1.0)

robot.hold()
print("Done. The session keeps running; press Q in its window or Ctrl-C to end it.")
