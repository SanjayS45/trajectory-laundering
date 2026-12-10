"""Bottle-cap task: plan, deploy-IK rehearsal, physics.

Run with the deploy stack's Python:
    OMP_NUM_THREADS=1 PYTHONPATH=. external/hexfellow-deploy-106/.venv/bin/python -m pytest tests/test_bottle_task.py
"""

import numpy as np
import pytest

pytest.importorskip("hexfellow_deploy")
pytest.importorskip("pinocchio")

from trajlaunder import bottle_task as bt  # noqa: E402
from trajlaunder import hexreach as hr  # noqa: E402
from trajlaunder import hexsim  # noqa: E402
from trajlaunder.bottle import Bottle, strokes_needed  # noqa: E402

bt.align_deploy_paths(log=lambda *a: None)
BOTTLE_SCENE = hasattr(hexsim.HexSim, "cap_turn_angle")
J7_LIMIT = 0.768          # rad, deploy model (the URDF says 0.785; the model keeps a margin)


def nominal_world():
    return hexsim.WorldParams()


def nominal_T(world):
    return bt.true_bottle_T(world)


@pytest.fixture(scope="module")
def world():
    return nominal_world()


@pytest.fixture(scope="module")
def checker(world):
    # Until hexsim has the bottle scene its collision geometry is the old
    # tower, which would sit exactly where the bottle stands.
    return hr.checker_for_world(world) if BOTTLE_SCENE else None


@pytest.fixture(scope="module")
def plan(world, checker):
    return bt.make_plan(world, bt.TaskConfig(), nominal_T(world), checker=checker)


def test_plan_poses_reachable_and_clear(plan, world, checker):
    cfg = bt.TaskConfig()
    assert plan.n_strokes == strokes_needed(np.radians(cfg.stroke_deg), cfg.turns_target)
    assert plan.n_strokes >= 5
    assert plan.margins["left"] >= cfg.min_margin
    assert plan.margins["right"] >= cfg.min_margin
    S = hr.seeds(6)
    for name, T in plan.poses.items():
        side = "left" if name.startswith("L_") else "right"
        q, ok, pe, re, lm = hr.best_solution(T, side, S, world.lift_m, margin=0.03)
        assert ok, f"{name}: {pe * 1e3:.1f} mm {re:.3f} rad margin {lm:.3f}"
        if checker is not None:
            ign = bt.CONTACT_KEYS if name in ("L_grasp",) else ()
            assert not checker.collisions(q, margin=0.002, ignore=ign, arms=(side,)), name


def test_strokes_respect_wrist_limits(plan, world):
    """Every stroke sample, on one continuous IK branch, keeps joint 7 (and
    every other joint) inside its limits with margin; one stroke never spans
    more than joint 7 can turn."""
    model = hr._model()[0]
    idx = hr.arm_indices(model, "right")
    lo, hi = model.lowerPositionLimit[idx], model.upperPositionLimit[idx]
    cfg = bt.TaskConfig()
    assert np.radians(cfg.stroke_deg) < 2 * J7_LIMIT
    S = hr.seeds(6)
    for k in range(plan.n_strokes):
        poses = plan.stroke_poses(k, cfg, n=9)
        q, ok, *_ = hr.best_solution(poses[0], "right", S, world.lift_m, margin=0.03)
        assert ok, f"stroke {k + 1} start"
        j7 = [q[idx][-1]]
        for T in poses[1:]:
            q2, ok, pe, re, lm = hr.solve(T, "right", q, world.lift_m, margin=0.03)
            assert ok, f"stroke {k + 1}: {pe * 1e3:.1f} mm, margin {lm:.3f}"
            assert np.max(np.abs(q2[idx] - q[idx])) < 0.5, "IK branch jump inside a stroke"
            assert np.all(q2[idx] > lo + 0.03) and np.all(q2[idx] < hi - 0.03)
            q = q2
            j7.append(q[idx][-1])
        assert max(np.abs(j7)) < J7_LIMIT - 0.03
        # helical: the tool rises THREAD_LEAD per turn
        dz = poses[-1][2, 3] - poses[0][2, 3]
        assert dz == pytest.approx(bt.THREAD_LEAD * cfg.stroke_deg / 360, abs=1e-6)


def test_rehearsal_through_deploy_ik(world, checker, monkeypatch):
    """The full task through the real deploy IK (kinematic plant): every
    transit, Cartesian move and stroke arrives."""
    if checker is None:
        monkeypatch.setattr(hr, "checker_for_world", lambda w: None)
    else:
        monkeypatch.setattr(hr, "checker_for_world", lambda w: checker)
    sim = hr.KinematicSim(world)
    cfg = bt.TaskConfig()
    r, plan = bt.run_task(sim, world, cfg, nominal_T(world), log=lambda *a: None)
    assert plan is not None, r.abort_reason
    assert r.stage == "done" and not r.aborted, r.abort_reason
    assert r.strokes_done == plan.n_strokes
    assert r.commanded_turn_deg >= 360 * bt.TURNS_TO_RELEASE
    for s in r.strokes:
        assert s["grasp_err_mm"] < bt.ARRIVE_POS * 1e3, s
        assert s["end_err_mm"] < bt.ARRIVE_POS * 1e3, s
        assert s["end_err_deg"] < np.degrees(bt.ARRIVE_ROT), s
    assert r.max_twist_lag_rad < cfg.abort_twist_lag


@pytest.mark.skipif(not BOTTLE_SCENE, reason="hexsim has no bottle scene (cap_turn_angle) yet")
def test_physics_cap_turns(world):
    """Physics through the deploy IK and MIT path: the cap must turn.
    Release is reported, not asserted (see the module report)."""
    cfg = bt.TaskConfig()
    with hexsim.HexSim(world=world) as sim:
        sim.idle(0.5)
        r, plan = bt.run_task(sim, world, cfg, nominal_T(world), log=print)
        sc = bt.score(sim, r)
    print(sc)
    assert plan is not None, r.abort_reason
    assert sc["cap_turn_deg"] > 90.0, sc
    assert sc["bottle_tilt_deg"] < cfg.abort_tilt_deg, sc
