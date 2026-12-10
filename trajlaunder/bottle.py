"""Water-bottle geometry: one source of truth for demos, planner and simulator.

Dimensions are the ones Maxwell measured for the UMI005/UMI006 bottle
(``bottle-replay/outputs/HexFellow wrist replay/placement.json``): a 16 oz
bottle, 182 mm tall, 66 mm body, 37 mm neck, 39 x 15 mm cap. The synthetic
demonstrations aim at poses computed here and the MuJoCo scene places the
bottle from the same numbers, so if the two drifted apart every trajectory
would miss by the drift and the retargeter would get the blame.

Frames
------
bottle frame: origin at the centre of the bottle's footprint ON the table,
z up along the bottle axis, x/y the bottle's own axes (a yaw about z; the
bottle is round, so yaw only matters for where the label and marker sit).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import se3

BODY_D = 0.06607          # m, body diameter
BODY_H = 0.162            # m, straight body before the shoulder
HEIGHT = 0.18209          # m, base to the top of the cap
NECK_D = 0.03701
CAP_D = 0.039
CAP_H = 0.015
CAP_CENTRE_Z = 0.177      # m above the base (Maxwell's fit to the loaded frames)
THREAD_LEAD = 0.003       # m of cap rise per turn
TURNS_TO_RELEASE = 1.0    # a loosened cap comes free after about one turn
BODY_GRASP_Z = 0.075      # m: where the left hand held the body in UMI005


@dataclass(frozen=True)
class Bottle:
    """A bottle standing on a table, in the robot (or demo) base frame."""

    base_xy: tuple = (0.55, 0.0)
    base_z: float = 0.0
    yaw: float = 0.0

    def frame(self) -> np.ndarray:
        """Bottle base pose: the task frame demonstrations are anchored to."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return se3.make_T(R, np.array([*self.base_xy, self.base_z]))

    def point(self, z: float) -> np.ndarray:
        """A point on the bottle axis, ``z`` above the base."""
        return np.array([self.base_xy[0], self.base_xy[1], self.base_z + z])

    def cap_centre(self) -> np.ndarray:
        return self.point(CAP_CENTRE_Z)

    def aabb(self):
        """Box around the body and neck, for the retargeter's collision check.

        Stops below the cap: the gripper is supposed to close on the cap, so
        the cap cannot also be an obstacle.
        """
        h = BODY_D / 2
        cx, cy = self.base_xy
        return (np.array([cx - h, cy - h, self.base_z]),
                np.array([cx + h, cy + h, self.base_z + CAP_CENTRE_Z - CAP_H]))

    def obstacles(self):
        return [self.aabb()]


def cap_grasp_pose(bottle: Bottle, standoff: float = 0.0, twist: float = 0.0,
                   rise: float = 0.0) -> np.ndarray:
    """Top-down pad-centre pose on the cap.

    Tool +z points down the bottle axis (the approach direction); tool x is
    the jaw-closing direction, rotated by ``twist`` about the bottle axis.
    ``standoff`` backs the tool off upward; ``rise`` is how far the cap has
    climbed the thread.
    """
    z_axis = np.array([0.0, 0.0, -1.0])
    a = bottle.yaw + twist
    x_axis = np.array([np.cos(a), np.sin(a), 0.0])
    y_axis = np.cross(z_axis, x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])
    p = bottle.cap_centre() + np.array([0.0, 0.0, standoff + rise])
    return se3.make_T(R, p)


def body_grasp_pose(bottle: Bottle, approach_yaw: float = np.pi / 2,
                    standoff: float = 0.0) -> np.ndarray:
    """Side pose on the body for the holding hand.

    ``approach_yaw`` is the direction (about world z) the hand comes FROM;
    the default approaches from +y, i.e. the robot's left. Tool +z points at
    the bottle axis, the jaws close horizontally.
    """
    toward = -np.array([np.cos(approach_yaw), np.sin(approach_yaw), 0.0])
    z_axis = toward
    x_axis = np.array([0.0, 0.0, 1.0])
    y_axis = np.cross(z_axis, x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])
    p = bottle.point(BODY_GRASP_Z) - toward * (BODY_D / 2 + standoff)
    return se3.make_T(R, p)


def strokes_needed(stroke_rad: float, turns: float = TURNS_TO_RELEASE) -> int:
    """Wrist strokes to turn the cap ``turns`` times, ``stroke_rad`` per stroke.

    The person turns a cap with the fingers' shear and a small wrist turn
    (2.5 deg rms in UMI005); a robot wrist has to ratchet: grip, turn,
    release, turn back. The Hexfellow's last wrist joint covers +/-45 deg, so
    one stroke is at most ~90 deg and a full turn takes at least four.
    """
    return int(np.ceil(2 * np.pi * turns / stroke_rad - 1e-9))
