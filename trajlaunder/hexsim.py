"""Hexfellow Maver X4 simulation through the robot's own control stack.

This replaces the UR5 stand-in. Nothing here re-implements the robot: the
kinematics, the Pink/Pinocchio IK, the MIT joint-servo commands and the MuJoCo
plant all come from the Hexfellow deploy repository
(``external/hexfellow-deploy-106``), wired exactly as its own benchmark runner
does in-process (``hexfellow_deploy/benchmark/run.py``). The controller profile
is ``umi_pink_real`` -- the one ``configs/hardware/desktop.yaml`` uses on the
real robot -- so a trajectory validated here is executed on hardware by the
identical IK and MIT path. Only the device adapter differs.

What this module adds on top, and nothing more:
  * a Jenga tower and table in the scene (passive MJCF assembly),
  * a stable-stacking contact configuration for the tower,
  * a small API: command pad-centre TCP trajectories, open/close the GP80,
    read measured TCP poses, block poses and contacts.

Run under the deploy repo's Python 3.10 environment:
    external/hexfellow-deploy-106/.venv/bin/python
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import qpsolvers  # noqa: F401,E402  -- must precede pinocchio (upstream requirement)

from .tower import BLOCK_H, BLOCK_L, BLOCK_W, Tower  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
HEX = PROJECT / "external" / "hexfellow-deploy-106"
CONTROLLER = HEX / "configs/controller/umi_pink_real.yaml"
BASE_SCENE = HEX / "configs/scenes/cube_on_table.yaml"
URDF = HEX / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"
ASSEMBLY = HEX / "configs/robot/maver_gp80.yaml"

SIDES = ("left", "right")


@dataclass
class WorldParams:
    """Everything about the physical world that real life will not match exactly.

    Nominal values are best estimates for a real Jenga set on a lab table;
    ``randomize`` draws a perturbed world for robustness testing.
    """
    table_top_z: float = 0.75          # m, standard lab table
    lift_m: float = 0.30               # m, robot torso lift (0..0.422), locked during the task
    start_pose: str = "carry"          # "carry" (deploy carry posture) or "hanging"
    # Layout chosen by search: 0.40 m is the only distance at which a VERTICAL
    # top-down grasp close to the tower face is reachable with clearance --
    # and the grasp must be close, because the push must stay under half a
    # block (37.5 mm) or the block tips and lifts the layer above (see
    # TaskConfig.push_depth).
    tower_xy: tuple = (0.40, 0.0)      # m in the robot base frame
    tower_yaw: float = 0.0             # rad
    n_layers: int = 12
    block_mass: float = 0.0169         # kg: 75x25x15 mm beech at ~600 kg/m^3
    block_friction: float = 0.40       # wood on wood
    # Per-block thickness scatter. Real sets vary by tenths of a mm -- that
    # is what makes some blocks loose. With 0 every block shares the load,
    # every block is "tight", and pushing any of them drags the layers above
    # (13 mm per 40 mm push in sim); a block 0.1 mm thinner drags nothing.
    block_height_sigma: float = 0.00015
    gap: float = 0.0004                # m, initial clearance between blocks
    # Tower seed. Seed 3 has a loose centre block in layer 8 (it carries 3% of
    # the load above); seeds 0 and 5 do not. The Monte Carlo draws seeds at
    # random -- this one just makes the nominal demo deterministic.
    seed: int = 3
    # ArUco marker on the table: how the head camera locates the tower.
    # Position is relative to the tower centre, in the tower frame.
    marker_id: int = 7
    marker_size: float = 0.06          # m, black-border edge length
    # Beside the tower on +y: on the table (the old (-0.11, 0.13) was off its
    # front edge), clear of both arms' work zones, and facing the head camera.
    marker_offset: tuple = (0.05, 0.11)   # +5 cm back: with the tower at 0.40 m the marker sat on the image edge
    # Poker held in the left gripper SIDEWAYS, across the jaws like a pencil:
    # it lies along the tool x axis while the gripper points down. Holding it
    # straight out along the approach axis forces the wrist to aim the
    # gripper horizontally, which this arm's +/-48/44 deg wrist can barely do
    # anywhere near table height (79 of 81 layouts statically infeasible).
    poker_section: float = 0.008       # m, square, so roll about its axis is free
    poker_reach: float = 0.10          # m, tip ahead of the pad centre along tool x


@dataclass
class RobotParams:
    """The robot-side reality gap: what the deploy sim idealizes.

    The deploy plant models each arm joint as an ideal torque source with
    perfect encoders and no friction, damping or reflected rotor inertia
    (its URDF has no <dynamics>). Real harmonic-drive joints have all of
    these, and the IK never knows their true values. Applied to the plant
    only; the IK keeps its nominal model, exactly as on hardware.
    """
    joint_damping: float = 0.0       # N m s/rad, every arm joint
    joint_friction: float = 0.0      # N m, Coulomb (frictionloss)
    joint_armature: float = 0.0      # kg m^2, reflected rotor inertia
    mass_scale: float = 1.0          # robot link masses/inertias vs model
    encoder_noise: float = 0.0       # rad, std of joint position noise
    latency_ticks: int = 0           # control ticks between command and actuation
    grip_force_scale: float = 1.0    # GP80 jaw force vs the sim's 15 N servo
    seed: int = 0


def tower_for(world: WorldParams) -> Tower:
    return Tower(n_layers=world.n_layers, base_xy=tuple(world.tower_xy),
                 base_z=world.table_top_z)


# ----------------------------------------------------------------------
# Scene generation
# ----------------------------------------------------------------------

def _tower_mjcf(world: WorldParams) -> str:
    """One passive MJCF fragment holding every block as a free body.

    Per-block thickness variation is the physical reason real Jenga towers
    have loose blocks; modelling it is what lets the risk/probing logic be
    tested against something other than a perfectly uniform stack.
    """
    rng = np.random.default_rng(world.seed)
    tower = tower_for(world)
    c, s = np.cos(world.tower_yaw), np.sin(world.tower_yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    cx, cy = world.tower_xy
    marker_png = _marker_png(world)
    lines = ['<mujoco model="jenga_tower">', "  <asset>",
             f'    <texture name="marker_tex" type="2d" file="{marker_png.name}" />',
             '    <material name="marker_mat" texture="marker_tex" />',
             "  </asset>", "  <worldbody>"]
    # Marker plate: welded to the table (no joint), never in contact.
    mx, my = world.marker_offset
    mp = Rz @ np.array([mx, my, 0.0]) + np.array([cx, cy, 0.0])
    # The texture is 8 cells across, of which the marker (black border
    # included) is 6, so the plate is 8/6 of the marker edge. (Was 10/8,
    # which rendered the marker 6% small -- caught by the perception check.)
    ms = world.marker_size * 8 / 6
    lines += [f'    <body name="marker" pos="{mp[0]:.5f} {mp[1]:.5f} '
              f'{world.table_top_z + 0.0005:.5f}" '
              f'quat="{np.cos(world.tower_yaw / 2):.6f} 0 0 {np.sin(world.tower_yaw / 2):.6f}">',
              f'      <geom name="marker_plate" type="box" size="{ms / 2:.5f} {ms / 2:.5f} 0.0005" '
              f'material="marker_mat" contype="0" conaffinity="0" />',
              "    </body>"]
    # Poker: kinematically attached to the left pad (rigid-grasp model). It
    # must collide with blocks ONLY. Robot geoms use contype 1/2 with
    # conaffinity 3 (measured), so the poker uses bit 4, which no robot geom
    # sets, and blocks accept it (conaffinity 7). An earlier version used bit 2:
    # the kinematic poker collided with its own gripper jaws at ~5 N per
    # contact and pinned the left arm 35 cm from its target.
    a = world.poker_section / 2
    L = 0.12
    lines += ['    <body name="poker" mocap="true" pos="0 0 2">',
              f'      <geom name="poker_geom" type="box" size="{L / 2:.4f} {a:.4f} {a:.4f}" '
              f'pos="{world.poker_reach - L / 2:.4f} 0 0" contype="4" conaffinity="0" '
              f'friction="0.5 0.005 0.0001" rgba="0.15 0.45 0.85 1" />',
              "    </body>"]
    # Track the running top of each layer so thickness variation stacks up.
    z_layer = world.table_top_z
    for layer in range(world.n_layers):
        hs = [BLOCK_H + world.block_height_sigma * rng.standard_normal()
              for _ in range(3)]
        h_layer = max(hs)
        for b in [x for x in tower.blocks() if x.layer == layer]:
            even = layer % 2 == 0
            hx = (BLOCK_L if even else BLOCK_W) / 2 - world.gap / 2
            hy = (BLOCK_W if even else BLOCK_L) / 2 - world.gap / 2
            hz = hs[b.slot] / 2 - world.gap / 4
            local = np.array([b.centre[0] - cx, b.centre[1] - cy, 0.0])
            p = Rz @ local + np.array([cx, cy, 0.0])
            z = z_layer + hs[b.slot] / 2
            shade = 0.70 + 0.06 * ((layer * 3 + b.slot) % 3)
            q = np.array([np.cos(world.tower_yaw / 2), 0, 0,
                          np.sin(world.tower_yaw / 2)])
            lines += [
                f'    <body name="{b.name}" pos="{p[0]:.5f} {p[1]:.5f} {z:.5f}" '
                f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">',
                f'      <freejoint name="{b.name}_free" />',
                f'      <geom name="{b.name}_geom" type="box" '
                f'size="{hx:.5f} {hy:.5f} {hz:.5f}" mass="{world.block_mass:.5f}" '
                f'friction="{world.block_friction:.3f} 0.005 0.0001" '
                f'condim="4" solref="0.004 1" solimp="0.95 0.99 0.001" '
                f'contype="1" conaffinity="7" '
                f'rgba="{shade:.2f} {shade * 0.78:.2f} {shade * 0.52:.2f} 1" />',
                "    </body>"]
        z_layer += h_layer
    lines += ["  </worldbody>", "</mujoco>"]
    return "\n".join(lines) + "\n"


def _marker_png(world: WorldParams) -> Path:
    """ArUco marker image (DICT_4X4_50) with a one-cell white margin."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    cell = 64
    img = cv2.aruco.generateImageMarker(d, world.marker_id, 6 * cell)
    img = cv2.copyMakeBorder(img, cell, cell, cell, cell, cv2.BORDER_CONSTANT, value=255)
    out = _MARKER_DIR / f"aruco_{world.marker_id}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))
    return out


_MARKER_DIR = Path(tempfile.gettempdir()) / "trajlaunder_markers"

CARRY_POSE = HEX / "configs/hardware/keyboard_carry_pose.yaml"


def start_joints(world: "WorldParams") -> dict:
    """Joint positions the episode starts from, by joint name.

    "carry": the deploy repo's operator-validated carry posture (upper arms
    down, forearms forward, hands at ~0.88 m). On hardware the robot takes
    this posture away from the table -- swinging into it at the table sweeps
    the hands through the tabletop -- and the base then drives to its station.
    "hanging": the deploy scene's arms-down pose. From there no collision-free
    route to the tower exists with the table 0.35 m out: every joint path
    swung the forearm or jaws into the table edge.
    """
    from hexfellow_deploy.robot.joints import JOINTS
    init = {n: float(v) for n, v in
            yaml.safe_load(BASE_SCENE.read_text())["robot"]["initial_joints"].items()}
    if world.start_pose == "carry":
        c = yaml.safe_load(CARRY_POSE.read_text())
        left = [n for n in JOINTS if "SLDASM_joint" in n]
        right = [n for n in JOINTS if "SLDASM2_joint" in n]
        init.update(zip(left, map(float, c["left_arm_rad"])))
        init.update(zip(right, map(float, c["right_arm_rad"])))
    init[JOINTS[0]] = float(world.lift_m)
    return {n: init[n] for n in JOINTS}


def build_scene_yaml(outdir: Path, world: WorldParams,
                     initial_joints: dict | None = None) -> Path:
    """Copy the deploy repo's table scene and swap in our table and tower."""
    from hexfellow_deploy.robot.joints import JOINTS

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    scene = yaml.safe_load(BASE_SCENE.read_text())
    for key in ("assembly", "source_checkout"):
        scene["robot"][key] = str((BASE_SCENE.parent / scene["robot"][key]).resolve())
    scene["camera"]["calibration"] = str(
        (BASE_SCENE.parent / scene["camera"]["calibration"]).resolve())
    if initial_joints is None:
        initial_joints = start_joints(world)
    scene["robot"]["initial_joints"] = {n: float(initial_joints[n]) for n in JOINTS}
    # The lift is locked by the IK at its measured height, so the task height
    # is chosen here, at startup -- as the operator would on the real robot.
    scene["robot"]["initial_joints"][JOINTS[0]] = float(world.lift_m)

    # Table: static boxes, top at table_top_z, in front of the robot.
    top_t = 0.04
    tx = world.tower_xy[0] + 0.18
    scene["entities"] = [dict(
        name="table", static=True, position_m=[float(tx), 0.0, 0.0],
        quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        boxes=[dict(name="top", position_m=[0.0, 0.0, world.table_top_z - top_t / 2],
                    size_m=[0.50, 0.80, top_t], rgba=[0.64, 0.42, 0.23, 1.0])]
        + [dict(name=f"leg_{i}", position_m=[sx * 0.21, sy * 0.36,
                                              (world.table_top_z - top_t) / 2],
                size_m=[0.05, 0.05, world.table_top_z - top_t],
                rgba=[0.38, 0.25, 0.14, 1.0])
           for i, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)])])]

    xml = outdir / "tower.xml"
    xml.write_text(_tower_mjcf(world))
    # The texture path in the MJCF is relative to the fragment's own folder.
    import shutil
    shutil.copy(_MARKER_DIR / f"aruco_{world.marker_id}.png",
                outdir / f"aruco_{world.marker_id}.png")
    scene["assemblies"] = [dict(
        name="tower", mjcf=str(xml.resolve()),
        sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),
        position_m=[0.0, 0.0, 0.0], quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        initial_joints={})]
    path = outdir / "scene.yaml"
    path.write_text(yaml.safe_dump(scene, sort_keys=False))
    return path


# ----------------------------------------------------------------------
# The simulator
# ----------------------------------------------------------------------

@dataclass
class TickLog:
    t: list = field(default_factory=list)
    tcp: dict = field(default_factory=lambda: {s: [] for s in SIDES})
    target: dict = field(default_factory=lambda: {s: [] for s in SIDES})
    q: list = field(default_factory=list)
    torque: list = field(default_factory=list)


class HexSim:
    """One simulated Hexfellow + tower, driven through the real control path."""

    def __init__(self, outdir: str | Path | None = None, world: WorldParams | None = None,
                 initial_joints: dict | None = None, keep_files: bool = False,
                 robot: RobotParams | None = None):
        import pinocchio as pin
        from hexfellow_deploy.control.umi_ik import UMIPinkIK
        from hexfellow_deploy.robot.assembly import load_assembly
        from hexfellow_deploy.robot.joints import JOINTS
        from hexfellow_deploy.robot.kinematics import Kinematics
        from hexfellow_deploy.robotics.control.motion_profile import load_motion_profile
        from hexfellow_deploy.simulation import SimulationPlant

        self.pin = pin
        self.JOINTS = JOINTS
        self.world = world or WorldParams()
        self.tower = tower_for(self.world)
        # Each build writes a full compiled robot model (~100 MB). Unless asked
        # to keep it, use a temp folder that close() deletes: on a nearly full
        # disk, dozens of leftover builds filled it completely.
        self._owns_dir = outdir is None or not keep_files
        self.outdir = Path(outdir) if outdir is not None else Path(
            tempfile.mkdtemp(prefix="hexsim_"))
        settings = yaml.safe_load(CONTROLLER.read_text())
        prof = settings["motion_profile"]
        prof_path = (HEX / f"robot_resources/config/control/motion_profiles/{prof}.yaml"
                     if not str(prof).endswith(".yaml") else HEX / prof)
        self.profile = load_motion_profile(prof_path)

        self.kin = Kinematics(URDF, load_assembly(ASSEMBLY))
        self.ik = UMIPinkIK(self.kin, CONTROLLER)
        self.dt = self.ik.dt

        scene = build_scene_yaml(self.outdir, self.world, initial_joints)
        self.plant = SimulationPlant(scene, self.outdir / "plant", profile=self.profile,
                                     effort_limits=self.profile.mit_servo.torque_limit_nm,
                                     realtime=False)
        self._configure_contacts()
        self.robot = robot or RobotParams()
        self._apply_robot_params()
        self._rng = np.random.default_rng(self.robot.seed)
        self._pending = []
        self.plant.acquire()
        m = self.plant.read()
        self.ik.initialize_reference(m, stationary_reference=True)
        self.seq = 0
        self.grip_cmd = {s: None for s in SIDES}
        # Hold targets start at the measured pad-centre poses.
        self.hold = {s: self.tcp(s) for s in SIDES}
        self.log = TickLog()
        m = self.model
        self.poker_mocap = int(self.model.body_mocapid[self._body_id("entity_tower_poker")])
        self.poker_attached = True
        self.fine_contact = False
        self._update_poker()
        from .hexreach import CollisionChecker
        self.checker = CollisionChecker(self.model, self.data)
        self.block_names = [b.name for b in self.tower.blocks()]
        self.block_bids = {n: self._body_id("entity_tower_" + n) for n in self.block_names}
        self.block_gids = {n: self._geom_id("entity_tower_" + n + "_geom")
                           for n in self.block_names}

    # -- model access ---------------------------------------------------

    @property
    def model(self):
        return self.plant.model

    @property
    def data(self):
        return self.plant.data

    def _body_id(self, name):
        return self.plant.mj.mj_name2id(self.model, self.plant.mj.mjtObj.mjOBJ_BODY, name)

    def _geom_id(self, name):
        return self.plant.mj.mj_name2id(self.model, self.plant.mj.mjtObj.mjOBJ_GEOM, name)

    def _configure_contacts(self):
        """Contact settings for a stable box stack.

        The deploy scene uses MuJoCo defaults, tuned for robot self-contact and
        grasping, not for 36 stacked boxes; with them a tower creeps apart at
        rest. Elliptic friction cones and a raised impratio are MuJoCo's
        recommended settings for stacking. Applied to the compiled model, the
        same way the deploy benchmark applies its evaluator-side changes.
        """
        mj = self.plant.mj
        self.model.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        self.model.opt.impratio = 10.0
        mj.mj_forward(self.model, self.data)

    def _apply_robot_params(self):
        rp = self.robot
        mj, m = self.plant.mj, self.model
        dofs = [int(m.joint(n).dofadr[0]) for n in self.plant.arm_names]
        m.dof_damping[dofs] += rp.joint_damping
        m.dof_frictionloss[dofs] += rp.joint_friction
        m.dof_armature[dofs] += rp.joint_armature
        if rp.mass_scale != 1.0:
            robot_bodies = [b for b in range(1, m.nbody)
                            if not m.body(b).name.startswith("entity_")]
            m.body_mass[robot_bodies] *= rp.mass_scale
            m.body_inertia[robot_bodies] *= rp.mass_scale
            mj.mj_setConst(m, mj.MjData(m))
        if rp.grip_force_scale != 1.0:
            for a in range(m.nu):
                if "jaw" in (m.actuator(a).name or ""):
                    m.actuator_forcerange[a] *= rp.grip_force_scale
        mj.mj_forward(m, self.data)

    def _sensed(self):
        """What the controller sees: encoders with noise, never ground truth."""
        m = self.plant.read()
        if self.robot.encoder_noise > 0:
            jp = dict(m["joint_positions"])
            for n in self.plant.arm_names:
                jp[n] = jp[n] + self._rng.normal(0.0, self.robot.encoder_noise)
            m = dict(m, joint_positions=jp)
        return m

    # -- state ----------------------------------------------------------

    def measured(self):
        return self.plant.read()

    def q(self) -> np.ndarray:
        m = self.plant.read()
        return np.array([m["joint_positions"][n] for n in self.JOINTS])

    def tcp(self, side: str) -> np.ndarray:
        """Measured pad-centre TCP pose (4x4) in the robot base frame."""
        # Frame bookkeeping, verified numerically: ``Kinematics.pose`` and the
        # MuJoCo ``*_tcp`` sites are ALREADY the pad centre (the policy frame
        # that ``UMIPinkIK.track`` takes). The IK core model's ``*_tcp`` frame
        # is the fingertip, pad = fingertip @ inv(policy_T_umi). An earlier
        # version applied that offset here a second time, putting every
        # measured pose -- and the held poker -- 17 mm off.
        self.kin.update(self.plant.read()["joint_positions"])
        T = self.kin.pose(side)
        if hasattr(T, "homogeneous"):
            return np.array(T.homogeneous)
        return np.asarray(T)

    def block_pose(self, name: str) -> np.ndarray:
        bid = self.block_bids[name]
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[bid].reshape(3, 3)
        T[:3, 3] = self.data.xpos[bid]
        return T

    def block_positions(self) -> np.ndarray:
        return np.array([self.data.xpos[self.block_bids[n]] for n in self.block_names])

    def _pad_pose_world(self, side: str) -> np.ndarray:
        """Pad-centre pose in the MuJoCo world frame (base frame + base pose)."""
        mj = self.plant.mj
        sid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, side + "_tcp")
        T = np.eye(4)
        T[:3, :3] = self.data.site_xmat[sid].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[sid]
        return T          # the site is already the pad centre (see tcp())

    def _update_poker(self):
        if not self.poker_attached:
            return
        T = self._pad_pose_world("left")
        self.data.mocap_pos[self.poker_mocap] = T[:3, 3]
        q = np.empty(4)
        self.plant.mj.mju_mat2Quat(q, T[:3, :3].flatten())
        self.data.mocap_quat[self.poker_mocap] = q

    def poker_tip(self) -> np.ndarray:
        T = self._pad_pose_world("left")
        return T[:3, 3] + T[:3, 0] * self.world.poker_reach      # along tool x

    def render_head(self, depth: bool = False):
        """Head (ZED) camera image, as the policy would see it on hardware."""
        from hexfellow_deploy.sim import scene as scn
        fn = scn.render_policy_depth if depth else scn.render_policy_rgb
        return fn(self.plant.scene, self.data) if fn.__code__.co_argcount >= 2 else fn(self.plant.scene)

    def render_head_depth_masked(self):
        """Head-camera depth (m) plus a mask of the robot's own pixels.

        The mask is what hardware gets by rendering the URDF at the measured
        joint state; here it comes from MuJoCo segmentation of robot geoms
        (and the poker it holds). Nothing about the tower is revealed.
        """
        mj = self.plant.mj
        cam = "policy_rgb"
        w, h = self.plant.scene.image_resolution_wh if hasattr(self.plant.scene, "image_resolution_wh") \
            else (640, 360)
        if getattr(self, "_seg_renderer", None) is None:
            self._seg_renderer = mj.Renderer(self.model, height=int(h), width=int(w))
        r = self._seg_renderer
        r.update_scene(self.data, camera=cam)
        # Depth from the deploy repo's renderer, which uses the calibrated
        # intrinsics (camera_k). MuJoCo's own camera puts the principal point
        # ~6 px off, which biased heights by 18-31 mm. The segmentation below
        # only builds the robot mask, so callers dilate it to absorb that.
        depth = np.asarray(self.render_head(depth=True), np.float32)
        r.enable_segmentation_rendering()
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        geom_ids = seg[..., 0]
        is_geom = seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)
        robot_geom = np.array([not self.model.body(int(b)).name.startswith("entity_")
                               or "poker" in self.model.body(int(b)).name
                               for b in self.model.geom_bodyid], bool)
        robot = np.zeros(geom_ids.shape, bool)
        robot[is_geom] = robot_geom[geom_ids[is_geom]]
        from scipy.ndimage import binary_dilation
        return depth, binary_dilation(robot, iterations=8)

    def contacts(self):
        """List of (body_a, body_b, normal_force_N) for current contacts."""
        mj = self.plant.mj
        out = []
        f = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            mj.mj_contactForce(self.model, self.data, i, f)
            a = self.model.body(int(self.model.geom_bodyid[c.geom1])).name
            b = self.model.body(int(self.model.geom_bodyid[c.geom2])).name
            out.append((a, b, float(f[0])))
        return out

    def gripper_width(self, side: str) -> float:
        g = self.plant.read()["gripper_state"][side]
        return g

    # -- stepping -------------------------------------------------------

    def tick(self, targets: dict | None = None, grip: dict | None = None,
             twists: dict | None = None):
        """One 100 Hz control tick through IK -> MIT -> plant.

        ``targets`` maps side -> 4x4 pad-centre pose; a side left out holds its
        last commanded pose (the IK always needs both arms).
        """
        if targets:
            for s, T in targets.items():
                self.hold[s] = np.asarray(T, dtype=float)
        if grip:
            self.grip_cmd.update(grip)
        m = self._sensed()
        t = float(m["timestamp_s"])
        kw = {}
        if twists is not None:
            kw = dict(body_twists={s: np.asarray(twists.get(s, np.zeros(6)), float)
                                   for s in SIDES}, sample_timestamp_s=t)
        self.ik.track({s: (self.hold[s][:3, 3], self.hold[s][:3, :3]) for s in SIDES}, **kw)
        try:
            q_ref, _ = self.ik.step(m)
        except RuntimeError as err:
            # Surface the deploy IK's own diagnosis: which QP constraint rows
            # conflicted. A bare "NoSolutionFound" is not actionable.
            info = getattr(self.ik.core, "_fault_info", None)
            detail = info[1] if isinstance(info, tuple) and len(info) > 1 else info
            raise RuntimeError(f"{err} | t={t:.2f}s | {detail}") from err
        cmd = dict(joint_positions=q_ref, base_velocity_body=[0.0, 0.0, 0.0],
                   gripper_open={s: (None if self.grip_cmd[s] is None
                                     else (1 if self.grip_cmd[s] else 0)) for s in SIDES})
        # Command latency: actuate the command from ``latency_ticks`` ago.
        self._pending.append((cmd, self.ik.last_result.mit))
        if len(self._pending) > self.robot.latency_ticks + 1:
            self._pending.pop(0)
        cmd_now, mit_now = self._pending[0]
        self.plant.submit(self.seq, cmd_now, mit_now)
        # While the poker is in contact, advance in physics-step chunks so it
        # follows the pad smoothly instead of jumping once per 20 ms tick.
        # Elsewhere one call per tick: each plant.advance carries the deploy
        # stack's validation overhead, and sub-stepping everywhere made the
        # sim 27x slower than real time.
        if self.fine_contact:
            n_sub = max(int(round(self.dt / self.model.opt.timestep)), 1)
            for _ in range(n_sub):
                self._update_poker()
                self.plant.advance(self.model.opt.timestep)
        else:
            self._update_poker()
            self.plant.advance(self.dt)
        if self.plant.acknowledgement(self.seq) is None:
            raise RuntimeError("MIT reference was not applied")
        self.seq += 1
        self.log.t.append(t)
        for s in SIDES:
            self.log.tcp[s].append(self.tcp(s))
            self.log.target[s].append(self.hold[s].copy())

    def idle(self, seconds: float, grip: dict | None = None):
        for _ in range(int(round(seconds / self.dt))):
            self.tick(grip=grip)

    def follow(self, side: str, times: np.ndarray, poses: np.ndarray,
               grip: np.ndarray | None = None, settle_s: float = 0.3):
        """Track a timed pad-centre trajectory with one arm, then settle."""
        times = np.asarray(times, float) - float(times[0])
        n = int(np.ceil(times[-1] / self.dt)) + 1
        from . import se3
        for k in range(n):
            tt = min(k * self.dt, times[-1])
            T = se3.resample_poses(times, poses, np.array([tt]))[0]
            g = None
            if grip is not None:
                g = {side: bool(np.interp(tt, times, grip) > 0.5)}
            self.tick({side: T}, grip=g)
        self.idle(settle_s)

    def close(self):
        self.plant.close()
        if self._owns_dir:
            import shutil
            shutil.rmtree(self.outdir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
