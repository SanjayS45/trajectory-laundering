"""Jenga tower geometry -- shared by the demo generator and the simulator.

Like the robot chain, this is a single source of truth: the synthetic
demonstrations aim at blocks whose poses come from here, and the MuJoCo scene
places blocks from the same function. If the two drifted apart, every trajectory
would miss by the drift and we would blame the retargeter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import se3

# Standard Jenga block, metres. Long axis x, short axis y, height z,
# before the per-layer 90-degree rotation is applied.
BLOCK_L = 0.075
BLOCK_W = 0.025
BLOCK_H = 0.015


@dataclass(frozen=True)
class Block:
    layer: int
    slot: int                 # 0, 1, 2 within the layer
    centre: np.ndarray        # (3,) world position
    along: np.ndarray         # (3,) unit vector along the block's long axis
    push: np.ndarray          # (3,) unit vector to push it along (out -> in)

    @property
    def name(self) -> str:
        return f"block_{self.layer}_{self.slot}"


@dataclass(frozen=True)
class Tower:
    n_layers: int = 12
    # 0.62 m out, not closer. Frontal pushes point the tool radially away from
    # the base; with a 20 cm tool, a tower at 0.50 m put the wrist centre ~8 cm
    # from the base axis at the standoff pose -- squarely in the UR5's shoulder
    # singularity, where every frontal push failed at its first waypoint. At
    # 0.62 m the wrist stays ~20 cm off-axis and the deepest push still sits
    # well inside the 0.85 m reach.
    base_xy: tuple = (0.62, 0.0)
    # The tower stands on a 10 cm riser. Not cosmetic: with the arm and tower
    # on the same surface, a horizontal push at layers 2-4 (4-7 cm up) forces
    # the wrist to within a link-radius of the table, and every IK branch and
    # tool roll failed the floor-clearance check. On the riser the lowest
    # candidate layer sits at ~14 cm. Recommended for the hardware setup too.
    base_z: float = 0.10
    riser_half: float = 0.055

    def blocks(self):
        """All blocks, bottom layer first.

        Layers alternate orientation by 90 degrees, as in a real tower. For an
        even layer the long axis is +x, so the three slots are offset in y and
        the exposed faces (the ones you can push) are the +/-x ends.
        """
        out = []
        cx, cy = self.base_xy
        for layer in range(self.n_layers):
            z = self.base_z + BLOCK_H * (layer + 0.5)
            even = (layer % 2 == 0)
            for slot in (-1, 0, 1):
                # Blocks are always pushed *away* from (or across in front of)
                # the robot, never back toward it. Pushing toward the base
                # would mean reaching around the far side of the tower, and
                # since IK knows nothing about the tower the arm would plan
                # straight through it.
                if even:
                    centre = np.array([cx, cy + slot * BLOCK_W, z])
                    along = np.array([1.0, 0.0, 0.0])
                    push = np.array([1.0, 0.0, 0.0])    # near face -> far side
                else:
                    centre = np.array([cx + slot * BLOCK_W, cy, z])
                    along = np.array([0.0, 1.0, 0.0])
                    push = np.array([0.0, -1.0, 0.0])   # +y side -> -y side
                out.append(Block(layer, slot + 1, centre, along, push))
        return out

    def height(self) -> float:
        return self.n_layers * BLOCK_H

    def aabb(self):
        """Axis-aligned bounding box of the whole tower, for the retargeter."""
        cx, cy = self.base_xy
        h = BLOCK_L / 2.0
        return (np.array([cx - h, cy - h, self.base_z]),
                np.array([cx + h, cy + h, self.base_z + self.height()]))

    def riser_aabb(self):
        cx, cy = self.base_xy
        h = self.riser_half
        return (np.array([cx - h, cy - h, 0.0]),
                np.array([cx + h, cy + h, self.base_z]))

    def obstacles(self):
        """Everything the arm must keep clear of, for the retargeter."""
        return [self.aabb(), self.riser_aabb()]

    def frame(self) -> np.ndarray:
        """Tower base pose: the task frame demonstrations are anchored to."""
        return se3.make_T(np.eye(3), np.array([self.base_xy[0],
                                               self.base_xy[1], self.base_z]))

    def block(self, layer: int, slot: int) -> Block:
        for b in self.blocks():
            if b.layer == layer and b.slot == slot:
                return b
        raise KeyError(f"no block at layer {layer} slot {slot}")


def grasp_pose(block: Block, approach_offset: float = 0.0) -> np.ndarray:
    """TCP pose that presents the tool tip to a block's exposed face.

    The tool's +z axis points along the push direction (into the tower), and
    the tool's +x is kept vertical-ish so the wrist stays in a sane posture.
    ``approach_offset`` backs the tool off along -push, so 0.06 means "6 cm
    short of contact".
    """
    z_axis = block.push / np.linalg.norm(block.push)
    # Choose a world-up reference and orthogonalize against the approach axis.
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(up, z_axis))) > 0.95:
        up = np.array([1.0, 0.0, 0.0])
    x_axis = up - np.dot(up, z_axis) * z_axis
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])

    # Contact point: the face of the block on the side we push from.
    half = BLOCK_L / 2.0 if abs(z_axis[0]) > 0.5 else BLOCK_L / 2.0
    face = block.centre - z_axis * half
    p = face - z_axis * approach_offset
    return se3.make_T(R, p)


def risk_score(block: Block, tower: Tower) -> float:
    """Heuristic extraction risk, lower is safer.

    Deliberately simple and interpretable rather than learned -- the course is
    a classical-robotics course and an explainable ranking is worth more in the
    report than a marginally better opaque one.

    Three terms:
      * centre slot -- the middle block of a layer is the safe pull, since the
        two outer blocks still straddle the layer below. This term *dominates*:
        in simulation every centre block succeeded (7/7) and every edge block
        collapsed the tower (14/14), so no amount of height advantage should
        rank an edge block above a centre one. An earlier weighting (-0.35,
        smaller than the height term's range) did exactly that, and was wrong.
      * height -- among blocks of the same slot type, higher carries less load
      * top-layer exclusion -- never pull from the top three layers, which are
        what keeps the stack vertical
    """
    frac_height = block.layer / max(tower.n_layers - 1, 1)
    centre_bonus = -1.5 if block.slot == 1 else 0.0
    load_above = 1.0 - frac_height          # 1 at the bottom, 0 at the top
    penalty = 5.0 if block.layer >= tower.n_layers - 3 else 0.0
    return float(load_above + centre_bonus + penalty)


def rank_blocks(tower: Tower):
    """Candidate blocks ordered safest-first."""
    return sorted(tower.blocks(), key=lambda b: risk_score(b, tower))
