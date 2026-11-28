"""MuJoCo scene generated from the same sources of truth as the solver.

The arm's bodies, joints and tool come from ``robot.Robot`` and the blocks from
``tower.Tower``. Nothing here is hand-transcribed, so a configuration the IK
solver calls feasible is, by construction, the configuration the simulator
executes. (``tests/test_scene.py`` checks that MuJoCo's forward kinematics
matches ours to sub-millimetre precision -- the claim is verified, not assumed.)

Modelling choices worth stating in the report:

* The arm is gravity-compensated (``gravcomp``) and driven by stiff joint
  position servos, which is how an industrial arm's own controller behaves.
  Tracking error in sim is therefore a meaningful predictor of hardware.
* Arm geoms collide with the tower and floor but not with each other; arm
  self-collision is checked kinematically in the retargeter instead. Letting
  MuJoCo resolve arm self-contacts would add spurious forces at the joints,
  where the simplified capsules overlap but the real links do not.
* The tower uses an elliptic friction cone and a raised impratio, the settings
  MuJoCo recommends for stable stacking; without them a 12-layer box tower
  creeps apart on its own.
"""

from __future__ import annotations

import numpy as np

from .robot import FLANGE_XYZ, LINK_RADII, PUSHER_RADIUS, Robot, rpy_to_R
from .tower import BLOCK_H, BLOCK_L, BLOCK_W, Tower

# Collision bitmasks: (contype, conaffinity). Two geoms collide when
# (a.contype & b.conaffinity) or (b.contype & a.conaffinity).
ARM = (2, 0)          # touches tower/floor, never itself
WORLD = (1, 3)        # floor and blocks touch everything



def _quat(R: np.ndarray) -> str:
    """Rotation matrix -> 'w x y z' quaternion string."""
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w, x = 0.25 * s, (m[2, 1] - m[1, 2]) / s
        y, z = (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x = (m[2, 1] - m[1, 2]) / s, 0.25 * s
        y, z = (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s
        y, z = 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s
        y, z = (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z])
    q /= np.linalg.norm(q)
    return " ".join(f"{v:.9f}" for v in q)


def _vec(v) -> str:
    return " ".join(f"{float(x):.6f}" for x in v)


def arm_xml(robot: Robot) -> str:
    """Nested bodies for the serial chain, ending in the pusher tool."""
    links = robot.links
    n = len(links)
    lines = []
    indent = "      "
    for i, link in enumerate(links):
        R = rpy_to_R(*link.rpy)
        lines.append(f'{indent}<body name="{link.name}_link" pos="{_vec(link.xyz)}" '
                     f'quat="{_quat(R)}" gravcomp="1">')
        lines.append(f'{indent}  <joint name="{link.name}" type="hinge" '
                     f'axis="{_vec(link.axis)}" range="{robot.q_min[i]:.4f} '
                     f'{robot.q_max[i]:.4f}" damping="2" armature="0.5"/>')
        # Capsule from this joint to the next one (or to the flange).
        nxt = links[i + 1].xyz if i + 1 < n else FLANGE_XYZ
        if np.linalg.norm(nxt) > 1e-6:
            lines.append(f'{indent}  <geom type="capsule" fromto="0 0 0 {_vec(nxt)}" '
                         f'size="{LINK_RADII[i]:.3f}" rgba="0.62 0.66 0.72 1" '
                         f'contype="{ARM[0]}" conaffinity="{ARM[1]}" mass="1.5"/>')
        lines.append(f'{indent}  <geom type="sphere" size="{LINK_RADII[i] * 1.05:.3f}" '
                     f'rgba="0.25 0.45 0.75 1" contype="{ARM[0]}" '
                     f'conaffinity="{ARM[1]}" mass="0.5"/>')
        indent += "  "

    # Pusher finger from the flange to the TCP, and a site marking the TCP
    # frame so the simulator can report the achieved tool pose.
    tool = np.array(robot.tool_xyz)
    flange = np.array(FLANGE_XYZ)
    lines.append(f'{indent}<geom name="pusher" type="capsule" '
                 f'fromto="{_vec(flange)} {_vec(tool - np.array([0, PUSHER_RADIUS, 0]))}" '
                 f'size="{PUSHER_RADIUS:.4f}" rgba="0.95 0.55 0.10 1" contype="{ARM[0]}" '
                 f'conaffinity="{ARM[1]}" mass="0.1" friction="0.4 0.005 0.0001"/>')
    lines.append(f'{indent}<site name="tcp" pos="{_vec(tool)}" '
                 f'quat="{_quat(rpy_to_R(*robot.tool_rpy))}" size="0.008" '
                 f'rgba="1 0 0 1"/>')

    for _ in range(n):
        indent = indent[:-2]
        lines.append(f"{indent}</body>")
    return "\n".join(lines)


def riser_xml(tower: Tower) -> str:
    cx, cy = tower.base_xy
    h = tower.riser_half
    return (f'    <geom name="riser" type="box" pos="{cx:.4f} {cy:.4f} '
            f'{tower.base_z / 2:.4f}" size="{h:.4f} {h:.4f} {tower.base_z / 2:.4f}" '
            f'rgba="0.35 0.36 0.40 1" friction="0.6 0.005 0.0001" '
            f'contype="{WORLD[0]}" conaffinity="{WORLD[1]}"/>')


def tower_xml(tower: Tower, gap: float = 0.0004) -> str:
    """One free body per block.

    Blocks are shrunk by ``gap`` laterally and vertically so the initial state
    has no interpenetration; they settle onto each other in the first few
    milliseconds instead of being violently pushed apart by the solver.
    """
    out = []
    for b in tower.blocks():
        even = b.layer % 2 == 0
        hx = (BLOCK_L if even else BLOCK_W) / 2 - gap / 2
        hy = (BLOCK_W if even else BLOCK_L) / 2 - gap / 2
        hz = BLOCK_H / 2 - gap / 4
        shade = 0.70 + 0.06 * ((b.layer * 3 + b.slot) % 3)
        out.append(
            f'    <body name="{b.name}" pos="{_vec(b.centre)}">\n'
            f'      <freejoint name="{b.name}_free"/>\n'
            f'      <geom name="{b.name}_geom" type="box" '
            f'size="{hx:.5f} {hy:.5f} {hz:.5f}" '
            f'rgba="{shade:.2f} {shade * 0.78:.2f} {shade * 0.52:.2f} 1" '
            f'density="600" friction="0.40 0.005 0.0001" '
            f'contype="{WORLD[0]}" conaffinity="{WORLD[1]}"/>\n'
            f'    </body>')
    return "\n".join(out)


def actuator_xml(robot: Robot, kp: float = 15000.0) -> str:
    return "\n".join(
        f'    <position name="act_{l.name}" joint="{l.name}" kp="{kp:.1f}" '
        f'dampratio="1" ctrlrange="{robot.q_min[i]:.4f} {robot.q_max[i]:.4f}"/>'
        for i, l in enumerate(robot.links))


def build_xml(robot: Robot | None = None, tower: Tower | None = None) -> str:
    robot = robot or Robot()
    tower = tower or Tower()
    cx, cy = tower.base_xy
    return f"""<mujoco model="trajlaunder_jenga">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic"
          impratio="10" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6"/>
  </visual>
  <default>
    <geom solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.86 0.87 0.89" rgb2="0.80 0.81 0.84"/>
    <material name="floor" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0.4 -0.6 1.6" dir="-0.2 0.4 -1" diffuse="0.7 0.7 0.7"/>
    <camera name="three_quarter" pos="1.30 -0.90 0.75" xyaxes="0.57 0.82 0 -0.32 0.22 0.92"/>
    <camera name="closeup" pos="1.05 -0.55 0.47" xyaxes="0.768 0.640 0 -0.209 0.251 0.945"/>
    <camera name="side" pos="{cx:.3f} -1.05 0.30" xyaxes="1 0 0 0 0 1"/>
    <geom name="floor" type="plane" size="2 2 0.05" material="floor"
          contype="{WORLD[0]}" conaffinity="{WORLD[1]}" friction="0.6 0.005 0.0001"/>
    <body name="base" pos="0 0 0">
      <geom type="cylinder" size="0.075 0.045" pos="0 0 0.045"
            rgba="0.2 0.2 0.22 1" contype="0" conaffinity="0"/>
{arm_xml(robot)}
    </body>
{riser_xml(tower)}
{tower_xml(tower)}
  </worldbody>
  <actuator>
{actuator_xml(robot)}
  </actuator>
</mujoco>
"""
