"""Regression tests for the Hexfellow simulation and Jenga task.

Each test pins a bug that was actually hit while building this, so it cannot
come back silently. Requires the deploy stack's Python 3.10 environment:

    external/hexfellow-deploy-106/.venv/bin/python -m pytest tests/test_hexfellow.py -q
"""

import numpy as np
import pytest

hexfellow_deploy = pytest.importorskip("hexfellow_deploy")

from trajlaunder import hexreach as hr  # noqa: E402
from trajlaunder import jenga_task as jt  # noqa: E402
from trajlaunder import se3  # noqa: E402
from trajlaunder.hexsim import HexSim, WorldParams  # noqa: E402

WORLD = WorldParams()          # the chosen layout: tower 0.42 m out, lift 0.3 m, carry start


@pytest.fixture(scope="module")
def sim():
    with HexSim(world=WORLD) as s:
        s.idle(0.6)
        yield s


def test_all_tcp_frames_agree(sim):
    """Bug: the pad-centre offset was applied twice (17 mm error).

    Kinematics.pose, the MuJoCo *_tcp site and the IK model's frame composed
    with inv(policy_T_umi) must all be the same pad-centre pose.
    """
    q = sim.q()
    for side in ("left", "right"):
        a, b, c = sim.tcp(side), hr.pad_pose(q, side), sim._pad_pose_world(side)
        assert np.linalg.norm(a[:3, 3] - b[:3, 3]) < 1e-4
        assert np.linalg.norm(c[:3, 3] - b[:3, 3]) < 1e-4
        assert se3.geodesic_angle(a[:3, :3], b[:3, :3]) < 1e-3


def test_tower_stands_at_rest(sim):
    p0 = sim.block_positions()
    sim.idle(1.0)
    assert np.linalg.norm(sim.block_positions() - p0, axis=1).max() < 1e-4


def test_poker_never_touches_the_robot(sim):
    """Bug: the poker shared a collision bit with the gripper jaws and pinned
    the left arm 35 cm from its target."""
    sim.idle(0.2)
    for a, b, _ in sim.contacts():
        if "poker" in a or "poker" in b:
            other = b if "poker" in a else a
            assert other.startswith("entity_tower_block"), other


def test_poker_follows_the_left_pad(sim):
    T = sim._pad_pose_world("left")
    assert np.linalg.norm(sim.data.mocap_pos[sim.poker_mocap] - T[:3, 3]) < 1e-5


def test_head_camera_locates_the_tower(sim):
    from trajlaunder import perception as pc
    T_cam = pc.camera_pose_in_base(sim.measured()["joint_positions"])
    T_est, info = pc.estimate_tower_pose(
        sim.render_head(), sim.plant.scene.camera_k, T_cam,
        marker_offset=WORLD.marker_offset, marker_size=WORLD.marker_size,
        marker_id=WORLD.marker_id, table_z=WORLD.table_top_z)
    assert T_est is not None
    assert np.linalg.norm(T_est[:2, 3] - np.array(WORLD.tower_xy)) < 0.006


def test_push_profile_is_monotone_and_in_the_slot():
    from trajlaunder import so100
    if not so100.have_data():
        pytest.skip("jenga-v2 not downloaded")
    cfg = jt.TaskConfig()
    demo = jt.choose_demo(so100.load_jenga_v2(), cfg.push_depth)
    depth = cfg.push_depth + cfg.preload_gap
    t, off = jt.push_profile(demo, depth, cfg.lateral_clip, v_max=0.02)
    assert np.all(np.diff(off[:, 0]) >= -1e-9)               # never backs up
    assert abs(off[-1, 0] - depth) < 1e-6                     # ends at depth
    assert np.max(np.abs(off[:, 1:])) <= cfg.lateral_clip + 1e-9
    v = np.diff(off[:, 0]) / np.diff(t)
    # Retimed to the limit. The retimer enforces speed at sample points; the
    # trapezoidal step between two samples can exceed it slightly (8% seen).
    assert v.max() <= 0.02 * 1.10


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


def test_start_pose_is_collision_free(sim):
    """The episode starts in the deploy repo's carry posture, clear of the
    table and tower (from the hanging pose no route to the tower existed)."""
    assert sim.checker.collisions(sim.q(), margin=0.01) == []


def test_parked_arm_does_not_veto_the_other(sim):
    """Bug: the right jaws parked 1 cm above the tower made every left-arm
    route 'collide'. Only the moving arm's contacts may count."""
    import mujoco  # noqa: F401
    q = sim.q()
    ch = sim.checker
    # Whatever the right arm touches, a left-only query ignores it.
    for a, b in ch.collisions(q, margin=0.05, arms=("left",)):
        assert "right_jaw" not in a + b and "SLDASM2" not in a + b


def test_plan_grasp_poses_clear_the_tower(sim):
    """Bug: a reachable grasp put the gripper body (58-130 mm above the pads)
    through the layers above the block. Planned poses must clear the tower."""
    cfg = jt.TaskConfig()
    T = se3.make_T(np.eye(3), [*WORLD.tower_xy, WORLD.table_top_z])
    plan = jt.make_plan(WORLD, cfg, T, checker=sim.checker)
    target = f"block_{cfg.layer}_{cfg.slot}"
    q0 = sim.q()
    for key in ("R_hover", "R_grasp", "R_pulled"):
        q, ok, *_ = hr.best_solution(plan.poses[key], "right", hr.seeds(6), WORLD.lift_m, margin=0.03,
                                     accept=lambda q: not sim.checker.collisions(
                                         q, margin=0.001, ignore=(target, "poker"), arms=("right",)))
        assert ok, key


def test_full_task_rehearses_through_the_deploy_ik():
    """End to end, kinematically: every transit validated collision-free and
    followed by the deploy IK; every Cartesian move arrives."""
    from trajlaunder import so100
    k = hr.KinematicSim(WORLD)
    cfg = jt.TaskConfig()
    T = se3.make_T(np.eye(3), [*WORLD.tower_xy, WORLD.table_top_z])
    demo = jt.choose_demo(so100.load_jenga_v2(), cfg.push_depth) if so100.have_data() else None
    plan = jt.make_plan(WORLD, cfg, T, demo=demo, checker=k.checker)
    r = jt.execute(k, plan, cfg, log=lambda m: None)
    assert r.stage == "done" and not r.aborted
