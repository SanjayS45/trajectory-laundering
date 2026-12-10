"""Regression tests for the Hexfellow simulation with the water-bottle scene.

Requires the deploy stack's Python 3.10 environment:

    OMP_NUM_THREADS=1 PYTHONPATH=. external/hexfellow-deploy-106/.venv/bin/python \
        -m pytest tests/test_hexfellow.py -q
"""

import numpy as np
import pytest

hexfellow_deploy = pytest.importorskip("hexfellow_deploy")

from trajlaunder import bottle as bt  # noqa: E402
from trajlaunder import hexreach as hr  # noqa: E402
from trajlaunder import se3  # noqa: E402
from trajlaunder.hexsim import HexSim, WorldParams, bottle_for  # noqa: E402

WORLD = WorldParams()          # nominal layout: bottle at (0.40, -0.08), lift 0.30, carry start
TURN = 2 * np.pi


@pytest.fixture(scope="module")
def sim():
    with HexSim(world=WORLD) as s:
        s.idle(0.6)
        yield s


def _torque_cap(sim, tau, seconds):
    """Twist the cap hinge 'by hand' (generalized force), in fine steps."""
    dof = sim._dturn
    sim.fine_contact = True
    try:
        for _ in range(int(round(seconds / sim.dt))):
            sim.data.qfrc_applied[dof] = tau
            sim.tick()
    finally:
        sim.data.qfrc_applied[dof] = 0.0
        sim.fine_contact = False


def test_all_tcp_frames_agree(sim):
    """Bug: the pad-centre offset was once applied twice (17 mm error).

    Kinematics.pose, the MuJoCo *_tcp site and the IK model's frame composed
    with inv(policy_T_umi) must all be the same pad-centre pose.
    """
    q = sim.q()
    for side in ("left", "right"):
        a, b, c = sim.tcp(side), hr.pad_pose(q, side), sim._pad_pose_world(side)
        assert np.linalg.norm(a[:3, 3] - b[:3, 3]) < 1e-4
        assert np.linalg.norm(c[:3, 3] - b[:3, 3]) < 1e-4
        assert se3.geodesic_angle(a[:3, :3], b[:3, :3]) < 1e-3


def test_bottle_and_cap_at_their_nominal_poses(sim):
    Tb = sim.bottle_pose()
    assert np.linalg.norm(Tb[:2, 3] - np.array(WORLD.bottle_xy)) < 1e-3
    assert abs(Tb[2, 3] - WORLD.table_top_z) < 1e-3
    cap = bottle_for(WORLD).cap_centre()
    assert np.linalg.norm(sim.cap_pose()[:3, 3] - cap) < 1e-3
    assert sim.bottle_tilt_deg() < 0.5


def test_bottle_and_cap_stand_at_rest(sim):
    pb, pc = sim.bottle_pose()[:3, 3], sim.cap_pose()[:3, 3]
    sim.idle(1.0)
    assert np.linalg.norm(sim.bottle_pose()[:3, 3] - pb) < 1e-4
    assert np.linalg.norm(sim.cap_pose()[:3, 3] - pc) < 1e-4
    assert sim.bottle_tilt_deg() < 0.5


def test_cap_does_not_turn_without_contact(sim):
    """Nothing touches the cap: it stays seated (no drift, no spin)."""
    assert not any("cap" in a + b for a, b, _ in sim.contacts())
    sim.idle(1.0)
    assert abs(sim.cap_turn_angle()) < 1e-3
    assert abs(sim.cap_rise()) < 1e-4
    assert not sim.cap_released()


def test_free_bottle_stands_on_the_table():
    """bottle_fixed=False: a free body that settles upright on the tabletop."""
    with HexSim(world=WorldParams(bottle_fixed=False)) as s:
        s.idle(1.0)
        assert s.bottle_tilt_deg() < 0.5
        assert abs(s.bottle_pose()[2, 3] - WORLD.table_top_z) < 1e-3
        assert abs(s.cap_turn_angle()) < 1e-3


def test_thread_raises_cap_by_lead_and_releases():
    """Screwing the cap joint 'by hand': rise = lead x turns while engaged,
    released after turns_to_release, liftable off, and screwable back on."""
    w = WorldParams(cap_friction=0.15)
    with HexSim(world=w) as s:
        s.idle(0.2)
        # Below the thread friction the cap does not move.
        _torque_cap(s, 0.10, 0.4)
        assert abs(s.cap_turn_angle()) < 1e-3
        # Above it, it unscrews; sample the screw relation on the way.
        dof = s._dturn
        s.fine_contact = True
        samples = []
        for _ in range(400):
            s.data.qfrc_applied[dof] = 0.18
            s.tick()
            if not s.cap_released():
                samples.append((s.cap_turn_angle(), s.cap_rise()))
            elif s.cap_turn_angle() > 1.2 * TURN:
                break
        s.data.qfrc_applied[dof] = 0.0
        s.fine_contact = False
        samples = np.array(samples)
        assert samples[-1, 0] > 0.8 * TURN                # it did turn most of a turn engaged
        expect = w.thread_lead * samples[:, 0] / TURN
        assert np.max(np.abs(samples[:, 1] - expect)) < 1e-4
        assert s.cap_released()
        assert s.cap_turn_angle() >= w.turns_to_release * TURN
        assert abs(s.cap_rise() - w.thread_lead * w.turns_to_release) < 3e-4
        # Released: a small upward force lifts it off; engaged it would not move.
        rdof = int(s.model.joint("entity_bottle_cap_rise").dofadr[0])
        s.data.qfrc_applied[rdof] = 0.3
        s.idle(0.3)
        s.data.qfrc_applied[rdof] = 0.0
        assert s.cap_rise() > 0.05
        s.idle(1.5)                                      # falls back onto the thread top
        assert abs(s.cap_rise() - w.thread_lead * w.turns_to_release) < 5e-4
        # Screw it back on: re-engages and returns to seated.
        _torque_cap(s, -0.18, 3.0)
        assert not s.cap_released()
        assert abs(s.cap_turn_angle()) < 0.05
        assert abs(s.cap_rise()) < 2e-4


def test_engaged_thread_carries_axial_load(sim):
    """Pushing down or pulling on an engaged cap barely moves it (< 1 mm at 10 N)."""
    rdof = int(sim.model.joint("entity_bottle_cap_rise").dofadr[0])
    for f in (10.0, -10.0):
        sim.data.qfrc_applied[rdof] = f
        sim.idle(0.3)
        assert abs(sim.cap_rise()) < 1e-3
    sim.data.qfrc_applied[rdof] = 0.0
    sim.idle(0.3)
    assert not sim.cap_released()


def test_start_pose_is_collision_free(sim):
    """The episode starts in the deploy repo's carry posture, clear of the
    table and the bottle."""
    assert sim.checker.collisions(sim.q(), margin=0.01) == []


def test_parked_arm_does_not_veto_the_other(sim):
    """Only the moving arm's contacts may count."""
    q = sim.q()
    for a, b in sim.checker.collisions(q, margin=0.05, arms=("left",)):
        assert "right_jaw" not in a + b and "SLDASM2" not in a + b


def test_head_camera_locates_the_bottle(sim):
    from trajlaunder import perception as pc
    T_cam = pc.camera_pose_in_base(sim.measured()["joint_positions"])
    T_est, info = pc.estimate_bottle_pose(
        sim.render_head(), sim.plant.scene.camera_k, T_cam,
        marker_offset=WORLD.marker_offset, marker_size=WORLD.marker_size,
        marker_id=WORLD.marker_id, table_z=WORLD.table_top_z)
    assert T_est is not None
    assert np.linalg.norm(T_est[:2, 3] - sim.bottle_pose()[:2, 3]) < 0.004


def test_nominal_grasps_are_reachable():
    """The nominal layout's reason to exist: a top-down cap grasp (right arm,
    at the cap and 8 cm above) and a side body grasp (left arm, from +y)
    solve with joint-limit margin on the deploy IK model."""
    b = bottle_for(WORLD)
    S = hr.seeds(10)
    for tw in np.radians([-45.0, 60.0]):
        for so in (0.0, 0.08):
            *_, ok, pe, re, lm = hr.best_solution(bt.cap_grasp_pose(b, standoff=so, twist=tw),
                                                  "right", S, WORLD.lift_m, margin=0.03)
            assert ok, (np.degrees(tw), so, pe, re, lm)
    for so in (0.0, 0.08):
        *_, ok, pe, re, lm = hr.best_solution(bt.body_grasp_pose(b, standoff=so),
                                              "left", S, WORLD.lift_m, margin=0.03)
        assert ok, (so, pe, re, lm)


def test_kinematic_rehearsal_follows_a_simple_move():
    """The deploy IK, run kinematically, must track a feasible move."""
    k = hr.KinematicSim(WORLD)
    T = k.tcp("left")
    G = T.copy()
    G[2, 3] += 0.05
    for i in range(1, 51):
        k.tick({"left": se3.interp_T(T, G, float(se3.min_jerk_scaling(i / 50)))})
    k.idle(0.5)
    assert np.linalg.norm(k.tcp("left")[:3, 3] - G[:3, 3]) < 0.005
