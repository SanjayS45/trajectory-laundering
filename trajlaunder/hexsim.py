"""Hexfellow Maver X4 simulation through the robot's own control stack.

Nothing here re-implements the robot: the kinematics, the Pink/Pinocchio IK,
the MIT joint-servo commands and the MuJoCo plant all come from the Hexfellow
deploy repository (``robot/hexfellow-deploy-106`` or
``external/hexfellow-deploy-106``), wired exactly as its own benchmark runner
does in-process (``hexfellow_deploy/benchmark/run.py``). The controller profile
is ``umi_pink_real`` -- the one ``configs/hardware/desktop.yaml`` uses on the
real robot -- so a trajectory validated here is executed on hardware by the
identical IK and MIT path. Only the device adapter differs.

What this module adds on top, and nothing more:
  * a table, a 16 oz water bottle with a threaded cap, and an ArUco marker
    plate on the table (one passive MJCF assembly, geometry from
    ``trajlaunder.bottle``),
  * a software thread model for the cap (below),
  * a small API: command pad-centre TCP trajectories, open/close the GP80,
    read measured TCP poses, bottle/cap state and contacts.

Thread model (what is modelled, what is not)
--------------------------------------------
The deploy scene loader imports passive assemblies with only ``asset`` and
``worldbody`` sections: no ``equality`` (so Maxwell's screw equality + weld
from ``bottle-replay/work/umi-demo/cap.py`` cannot be used), no tendons, no
actuators. So the cap is a child body of the bottle with two passive joints
about/along the bottle axis:

  * ``cap_turn`` (hinge, bottle z): the cap's rotation, unscrew positive.
    Its ``frictionloss`` is ``WorldParams.cap_friction`` (N m): the torque the
    thread resists with. The hinge's lower limit is the seated position, so
    the cap cannot be over-tightened.
  * ``cap_rise`` (slide, bottle z): how far the cap has climbed the thread.

The screw coupling rise = lead * turn / (2 pi) is enforced in software once
per control tick (20 ms) by moving the slide's joint limits onto that value
(a +/-10 um window, stiff ``solreflimit``), so MuJoCo's constraint solver
holds the cap at the thread height implicitly and stably. Axial loads (a
gripper pressing down or pulling up) are carried by the thread into the
bottle, as on a real self-locking thread, with a soft-constraint compliance
of ~0.04 mm/N (0.8 mm at 20 N; the slide carries 20 g of armature to keep it
that stiff, which also adds 20 g of apparent mass to a lifted-off cap).
Axial load does NOT back-drive the turn. Over one tick the rise lags the turn by at most lead * dturn / 2pi
(10 um at 1 rad/s).

Once the cap has turned ``turns_to_release`` turns it is released: the slide
range opens to [release rise, release rise + 0.25 m] (the cap sits on the
top of the thread under gravity and can be lifted straight off) and the hinge
friction drops to 0.002 N m (no thread, only grease). Turning a released cap back down in the screwing direction while
it sits on the thread top re-engages the thread from that point (the thread
phase is re-zeroed), which is what makes re-screwing possible.

Not modelled: thread pitch helix contact, break-away torque higher than the
running torque (one Coulomb value), torque rising as the cap seats, the cap
tilting or sliding sideways off the axis once released (it stays on the
bottle axis -- a 25 cm vertical lift-off, not a free body), cap/neck contact
(the neck stops short of the cap; the thread is the joint), and bottle
deformation under the holding hand.

The bottle is either welded to the table (``bottle_fixed=True``, the default:
the "held perfectly" approximation of the other hand) or a free body standing
on the table (``bottle_fixed=False``), which then has to be held by the left
gripper or it spins with the cap: a 0.5 kg bottle's base friction resists only
~0.05 N m, below the default 0.15 N m thread torque.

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

from . import bottle as bt  # noqa: E402
from .bottle import Bottle  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]


def _find_deploy() -> Path:
    """The deploy checkout matching the installed ``hexfellow_deploy`` package.

    The scene builder refuses robot resources from a different commit than
    the one the interpreter imports, so a checkout is only usable if it is the
    one the package comes from. Fallback (package not installed yet): the
    first populated checkout, robot/ (team copy) then external/.
    """
    import importlib.util
    spec = importlib.util.find_spec("hexfellow_deploy")
    if spec is not None and spec.origin:
        for parent in Path(spec.origin).resolve().parents:
            if (parent / "configs/controller/umi_pink_real.yaml").exists():
                return parent
    for cand in (PROJECT / "robot" / "hexfellow-deploy-106",
                 PROJECT / "external" / "hexfellow-deploy-106"):
        if (cand / "configs/controller/umi_pink_real.yaml").exists():
            return cand
    return PROJECT / "external" / "hexfellow-deploy-106"


HEX = _find_deploy()
CONTROLLER = HEX / "configs/controller/umi_pink_real.yaml"
BASE_SCENE = HEX / "configs/scenes/cube_on_table.yaml"
URDF = HEX / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"
ASSEMBLY = HEX / "configs/robot/maver_gp80.yaml"

SIDES = ("left", "right")
ASSEMBLY_NAME = "bottle"
PREFIX = f"entity_{ASSEMBLY_NAME}_"
LIFT_OFF_TRAVEL = 0.25          # m of free vertical travel once the cap is released
CAP_DAMPING = 0.01              # N m s/rad on the cap hinge (thread grease); keeps a
                                # free-spinning cap slow enough for the per-tick coupling
THREAD_WINDOW = 1e-5            # m, half-width of the slide window that enforces the lead


@dataclass
class WorldParams:
    """Everything about the physical world that real life will not match exactly.

    Nominal values are best estimates for a 16 oz water bottle on a lab table.
    """
    table_top_z: float = 0.75          # m, standard lab table
    lift_m: float = 0.30               # m, robot torso lift (0..0.422), locked during the task
    start_pose: str = "carry"          # "carry" (deploy carry posture) or "hanging"
    # Layout chosen by a hexreach scan (lift 0.2/0.3, x 0.36-0.44, y -0.12..0):
    # at lift 0.30 and (0.40, -0.08) a top-down cap grasp for the right arm is
    # reachable with 3 cm joint margin, at the grasp and 8 cm above it, for
    # jaw twists -90..-15 and +45..+90 deg (not near 0: wrist limits), and a
    # side body grasp for the left arm from 90 or 120 deg approach (margin
    # 0.18 / 0.54 rad). Moving the bottle toward y=0 or x>0.44 loses the
    # 90 deg body approach; lift 0.20 loses most cap twists with standoff.
    bottle_xy: tuple = (0.40, -0.08)   # m, bottle footprint centre in the robot base frame
    bottle_yaw: float = 0.0            # rad (only places the marker; the bottle is round)
    bottle_mass: float = 0.50          # kg, full 16 oz bottle
    bottle_fixed: bool = True          # True: welded to the table ("held" approximation)
    bottle_friction: float = 0.6       # bottle on table / on the gripper pads
    cap_friction: float = 0.15         # N m, thread resisting torque (hinge frictionloss)
    cap_mass: float = 0.003            # kg
    cap_surface_friction: float = 1.0  # ribbed cap on rubber pads
    thread_lead: float = bt.THREAD_LEAD           # m of rise per turn
    turns_to_release: float = bt.TURNS_TO_RELEASE  # turns until the cap comes free
    # ArUco marker on the table: how the head camera locates the bottle.
    # Position relative to the bottle footprint centre, in the bottle frame.
    marker_id: int = 7
    marker_size: float = 0.06          # m, black-border edge length
    # 6 cm behind and 9 cm left of the bottle centre ((0.46, 0.01) in the
    # base frame for the nominal layout): seen whole by the head camera,
    # not hidden by the bottle or by the right arm over the cap, and away
    # from the left hand's approach from +y. Chosen by run_perception_eval:
    # the localisation error grows with the marker's distance from the
    # bottle (yaw error x lever arm), and beside the bottle, (0, 0.11), it
    # falls off the image's bottom edge for 20% of placements.
    marker_offset: tuple = (0.06, 0.09)
    seed: int = 0                      # reserved for randomised worlds; the nominal scene is deterministic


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


def bottle_for(world: WorldParams) -> Bottle:
    """The bottle geometry object for a world (robot base frame, base on the table)."""
    return Bottle(base_xy=tuple(world.bottle_xy), base_z=world.table_top_z,
                  yaw=world.bottle_yaw)


# ----------------------------------------------------------------------
# Scene generation
# ----------------------------------------------------------------------

def _quat_z(a: float) -> str:
    return f"{np.cos(a / 2):.6f} 0 0 {np.sin(a / 2):.6f}"


def _bottle_mjcf(world: WorldParams) -> str:
    """One passive MJCF fragment: bottle (+ threaded cap) and marker plate."""
    cx, cy = world.bottle_xy
    z0 = world.table_top_z
    yaw = world.bottle_yaw
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    marker_png = _marker_png(world)
    lines = ['<mujoco model="water_bottle">', "  <asset>",
             f'    <texture name="marker_tex" type="2d" file="{marker_png.name}" />',
             '    <material name="marker_mat" texture="marker_tex" />',
             "  </asset>", "  <worldbody>"]
    # Marker plate: welded to the table (no joint), never in contact. The
    # texture is 8 cells across, of which the marker (black border included)
    # is 6, so the plate is 8/6 of the marker edge.
    mx, my = world.marker_offset
    mp = Rz @ np.array([mx, my, 0.0]) + np.array([cx, cy, 0.0])
    ms = world.marker_size * 8 / 6
    lines += [f'    <body name="marker" pos="{mp[0]:.5f} {mp[1]:.5f} {z0 + 0.0005:.5f}" '
              f'quat="{_quat_z(yaw)}">',
              f'      <geom name="marker_plate" type="box" size="{ms / 2:.5f} {ms / 2:.5f} 0.0005" '
              f'material="marker_mat" contype="0" conaffinity="0" />',
              "    </body>"]
    # Bottle: body cylinder + neck cylinder, frame origin at the footprint
    # centre on the table. Mass on the body geom; the neck is massless.
    rb, hb = bt.BODY_D / 2, bt.BODY_H
    rn = bt.NECK_D / 2
    cap_bot = bt.CAP_CENTRE_Z - bt.CAP_H / 2
    # The neck stops 0.5 mm below the cap skirt. A fixed bottle is part of
    # the world body, and MuJoCo does not filter contacts between a world
    # child and its own child, so a neck reaching inside the cap would push
    # the cap off its thread.
    neck_h = cap_bot - hb - 0.0005
    surf = (f'friction="{world.bottle_friction:.3f} 0.005 0.0001" condim="4" '
            f'contype="1" conaffinity="3"')
    # A free bottle starts 0.2 mm up and settles onto the table.
    zb = z0 if world.bottle_fixed else z0 + 0.0002
    lines += [f'    <body name="body" pos="{cx:.5f} {cy:.5f} {zb:.5f}" quat="{_quat_z(yaw)}">']
    if not world.bottle_fixed:
        lines += ['      <freejoint name="bottle_free" />']
    lines += [
        f'      <geom name="body_geom" type="cylinder" size="{rb:.5f} {hb / 2:.5f}" '
        f'pos="0 0 {hb / 2:.5f}" mass="{world.bottle_mass:.4f}" {surf} '
        f'rgba="0.55 0.75 0.95 0.85" />',
        f'      <geom name="neck_geom" type="cylinder" size="{rn:.5f} {neck_h / 2:.5f}" '
        f'pos="0 0 {hb + neck_h / 2:.5f}" mass="0.0001" {surf} rgba="0.75 0.88 1.0 0.85" />',
        # Cap: hinge (turn) + slide (rise) about/along the bottle axis.
        f'      <body name="cap" pos="0 0 {bt.CAP_CENTRE_Z:.5f}">',
        f'        <joint name="cap_turn" type="hinge" axis="0 0 1" limited="true" '
        f'range="0 1000" frictionloss="{world.cap_friction:.4f}" damping="{CAP_DAMPING}" '
        f'armature="0.0005" solreflimit="0.004 1" '
        f'solreffriction="0.004 1" solimpfriction="0.99 0.999 0.001 0.5 2" />',
        f'        <joint name="cap_rise" type="slide" axis="0 0 1" limited="true" '
        f'range="-0.00001 0.00001" damping="0.05" armature="0.02" solreflimit="0.004 1" />',
        f'        <geom name="cap_geom" type="cylinder" size="{bt.CAP_D / 2:.5f} {bt.CAP_H / 2:.5f}" '
        f'mass="{world.cap_mass:.4f}" friction="{world.cap_surface_friction:.3f} 0.005 0.0001" '
        f'condim="4" contype="1" conaffinity="3" rgba="0.15 0.35 0.85 1" />',
        # Two ribs make the cap's turn visible in the head camera.
        f'        <geom name="cap_mark" type="box" size="{bt.CAP_D / 2 - 0.002:.5f} 0.0015 0.0005" '
        f'pos="0 0 {bt.CAP_H / 2:.5f}" contype="0" conaffinity="0" mass="0" rgba="1 1 1 1" />',
        "      </body>",
        "    </body>",
        "  </worldbody>", "</mujoco>"]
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
    "hanging": the deploy scene's arms-down pose. With the table this close,
    routes out of it swing the forearm or jaws into the table edge.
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
    """Copy the deploy repo's table scene and swap in our table and bottle."""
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

    # Table: static boxes, top at table_top_z, front edge 7 cm in front of
    # the bottle centre (x), centred on y = 0.
    top_t = 0.04
    tx = world.bottle_xy[0] + 0.18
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

    xml = outdir / "bottle.xml"
    xml.write_text(_bottle_mjcf(world))
    # The texture path in the MJCF is relative to the fragment's own folder.
    import shutil
    shutil.copy(_MARKER_DIR / f"aruco_{world.marker_id}.png",
                outdir / f"aruco_{world.marker_id}.png")
    scene["assemblies"] = [dict(
        name=ASSEMBLY_NAME, mjcf=str(xml.resolve()),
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
    """One simulated Hexfellow + bottle, driven through the real control path."""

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
        self.bottle = bottle_for(self.world)
        # Each build writes a full compiled robot model (~100 MB). Unless asked
        # to keep it, use a temp folder that close() deletes: on a nearly full
        # disk, dozens of leftover builds filled it completely.
        self._owns_dir = outdir is None or not keep_files
        self.outdir = Path(outdir) if outdir is not None else Path(
            tempfile.mkdtemp(prefix="hexsim_"))
        self.plant = None
        try:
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
        except BaseException:
            self.close()
            raise
        self._configure_contacts()
        self.robot = robot or RobotParams()
        self._apply_robot_params()
        self._rng = np.random.default_rng(self.robot.seed)
        self._pending = []
        self._init_thread()
        self.plant.acquire()
        m = self.plant.read()
        self.ik.initialize_reference(m, stationary_reference=True)
        self.seq = 0
        self.grip_cmd = {s: None for s in SIDES}
        # Hold targets start at the measured pad-centre poses.
        self.hold = {s: self.tcp(s) for s in SIDES}
        self.log = TickLog()
        self.fine_contact = False
        from .hexreach import CollisionChecker
        self.checker = CollisionChecker(self.model, self.data)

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
        """Elliptic friction cones and a raised impratio: MuJoCo's recommended
        settings for objects held by friction (a cap twisted between pads).
        Applied to the compiled model, the same way the deploy benchmark
        applies its evaluator-side changes."""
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

    # -- thread model (see module docstring) ----------------------------

    def _init_thread(self):
        m = self.model
        self.bottle_bid = self._body_id(PREFIX + "body")
        self.cap_bid = self._body_id(PREFIX + "cap")
        self.marker_bid = self._body_id(PREFIX + "marker")
        jt, jr = m.joint(PREFIX + "cap_turn"), m.joint(PREFIX + "cap_rise")
        self._jturn, self._jrise = int(jt.id), int(jr.id)
        self._qturn, self._qrise = int(jt.qposadr[0]), int(jr.qposadr[0])
        self._dturn = int(jt.dofadr[0])
        self._phase = 0.0                     # hinge angle of the seated cap
        self._released = False
        self._release_angle = 2 * np.pi * self.world.turns_to_release
        self._release_rise = self.world.thread_lead * self.world.turns_to_release
        self._max_turn_released = 0.0
        self._update_thread()

    def _thread_rise(self, turn: float) -> float:
        return self.world.thread_lead * turn / (2 * np.pi)

    def _update_thread(self):
        """Move the slide limits onto the screw relation (or open them)."""
        m = self.model
        turn = self.cap_turn_angle()
        rise = self.cap_rise()
        if not self._released and turn >= self._release_angle:
            self._released = True
            self._max_turn_released = turn
            m.jnt_range[self._jrise] = [self._release_rise - THREAD_WINDOW,
                                        self._release_rise + LIFT_OFF_TRAVEL]
            # Off the thread only the cap's own contact friction remains.
            m.dof_frictionloss[self._dturn] = 0.002
        elif self._released:
            self._max_turn_released = max(self._max_turn_released, turn)
            seated = rise < self._release_rise + 0.0015
            if seated and turn < self._max_turn_released - 0.1:
                # Screwed back down onto the thread top: re-engage, re-zeroing
                # the thread phase so the cap is just below the release point.
                self._released = False
                self._phase = float(self.data.qpos[self._qturn]) - (self._release_angle - 0.1)
                m.jnt_range[self._jturn] = [self._phase, 1000.0]
                m.dof_frictionloss[self._dturn] = self.world.cap_friction
        if not self._released:
            r = self._thread_rise(self.cap_turn_angle())
            m.jnt_range[self._jrise] = [r - THREAD_WINDOW, r + THREAD_WINDOW]

    def set_cap_turn(self, turn: float):
        """Teleport the cap to ``turn`` rad unscrewed (rise follows the thread).

        For tests and scenario set-up only; never called by the task.
        """
        self.data.qpos[self._qturn] = self._phase + float(turn)
        self.data.qpos[self._qrise] = self._thread_rise(min(turn, self._release_angle))
        self.data.qvel[self._dturn] = 0.0
        self._update_thread()
        self.plant.mj.mj_forward(self.model, self.data)

    # -- state ----------------------------------------------------------

    def _sensed(self):
        """What the controller sees: encoders with noise, never ground truth."""
        m = self.plant.read()
        if self.robot.encoder_noise > 0:
            jp = dict(m["joint_positions"])
            for n in self.plant.arm_names:
                jp[n] = jp[n] + self._rng.normal(0.0, self.robot.encoder_noise)
            m = dict(m, joint_positions=jp)
        return m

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
        # is the fingertip, pad = fingertip @ inv(policy_T_umi).
        self.kin.update(self.plant.read()["joint_positions"])
        T = self.kin.pose(side)
        if hasattr(T, "homogeneous"):
            return np.array(T.homogeneous)
        return np.asarray(T)

    def _world_pose(self, bid: int) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[bid].reshape(3, 3)
        T[:3, 3] = self.data.xpos[bid]
        return T

    def _base_from_world(self) -> np.ndarray:
        """inv(robot base pose): the base can creep slightly on its planar joints."""
        return np.linalg.inv(self._world_pose(self._body_id("mobile_base")))

    def bottle_pose(self) -> np.ndarray:
        """Bottle base pose (footprint centre on the table), robot base frame."""
        return self._base_from_world() @ self._world_pose(self.bottle_bid)

    def cap_pose(self) -> np.ndarray:
        """Cap centre pose (z along the bottle axis), robot base frame."""
        return self._base_from_world() @ self._world_pose(self.cap_bid)

    def cap_turn_angle(self) -> float:
        """Rad the cap has turned from seated, unscrewing positive."""
        return float(self.data.qpos[self._qturn]) - self._phase

    def cap_rise(self) -> float:
        """M the cap has risen from seated along the bottle axis."""
        return float(self.data.qpos[self._qrise])

    def cap_released(self) -> bool:
        return bool(self._released)

    def bottle_tilt_deg(self) -> float:
        """Angle of the bottle axis from vertical."""
        zz = float(self.data.xmat[self.bottle_bid].reshape(3, 3)[2, 2])
        return float(np.degrees(np.arccos(np.clip(zz, -1.0, 1.0))))

    def _pad_pose_world(self, side: str) -> np.ndarray:
        """Pad-centre pose in the MuJoCo world frame (base frame + base pose)."""
        mj = self.plant.mj
        sid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, side + "_tcp")
        T = np.eye(4)
        T[:3, :3] = self.data.site_xmat[sid].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[sid]
        return T          # the site is already the pad centre (see tcp())

    def render_head(self, depth: bool = False):
        """Head (ZED) camera image, as the policy would see it on hardware."""
        from hexfellow_deploy.sim import scene as scn
        fn = scn.render_policy_depth if depth else scn.render_policy_rgb
        return fn(self.plant.scene, self.data) if fn.__code__.co_argcount >= 2 else fn(self.plant.scene)

    def render_head_depth_masked(self):
        """Head-camera depth (m) plus a mask of the robot's own pixels.

        The mask is what hardware gets by rendering the URDF at the measured
        joint state; here it comes from MuJoCo segmentation of robot geoms.
        Nothing about the bottle is revealed.
        """
        mj = self.plant.mj
        cam = "policy_rgb"
        w, h = self.plant.scene.camera_size_wh
        if getattr(self, "_seg_renderer", None) is None:
            self._seg_renderer = mj.Renderer(self.model, height=int(h), width=int(w))
        r = self._seg_renderer
        r.update_scene(self.data, camera=cam)
        # Depth from the deploy repo's renderer, which uses the calibrated
        # intrinsics (camera_k). MuJoCo's own camera puts the principal point
        # ~6 px off; the segmentation below only builds the robot mask, so it
        # is dilated to absorb that.
        depth = np.asarray(self.render_head(depth=True), np.float32)
        r.enable_segmentation_rendering()
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        geom_ids = seg[..., 0]
        is_geom = seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)
        robot_geom = np.array([not self.model.body(int(b)).name.startswith("entity_")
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

    def gripper_width(self, side: str):
        return self.plant.read()["gripper_state"][side]

    # -- stepping -------------------------------------------------------

    def tick(self, targets: dict | None = None, grip: dict | None = None,
             twists: dict | None = None):
        """One control tick through IK -> MIT -> plant.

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
        # ``fine_contact``: advance in single physics steps and update the
        # thread coupling after each (use while twisting the cap). Elsewhere
        # one call per tick: each plant.advance carries the deploy stack's
        # validation overhead, and sub-stepping everywhere is much slower.
        if self.fine_contact:
            n_sub = max(int(round(self.dt / self.model.opt.timestep)), 1)
            for _ in range(n_sub):
                self.plant.advance(self.model.opt.timestep)
                self._update_thread()
        else:
            self.plant.advance(self.dt)
            self._update_thread()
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
        try:
            if getattr(self, "plant", None) is not None:
                self.plant.close()
        finally:
            if self._owns_dir:
                import shutil
                shutil.rmtree(self.outdir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
