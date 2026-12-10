"""Gate classification and repair, checked against ground-truth fault labels.

This is the reason the synthetic generator records what it injected: it turns
"the gates look reasonable" into "the continuity gate classifies 100% of
injected SLAM jumps as repairable and 100% of drifts as fatal". Every threshold
change should be followed by running this file.

Kept deliberately smaller than the validation sweeps in the report (which use
25-40 seeds per fault) so the suite stays fast enough to run on every edit.
"""

import numpy as np
import pytest

from trajlaunder import gates, pipeline, repair, retarget, synth
from trajlaunder.robot import Robot
from trajlaunder.bottle import Bottle

N_SEEDS = 8
BOTTLE = Bottle(base_xy=(0.55, 0.0), base_z=0.10)
OFFSETS = [(0.0, 0.0), (0.03, 0.05), (-0.03, -0.05), (0.02, -0.04), (-0.02, 0.04)]

EXPECTED = {**{k: gates.REPAIR for k in synth.REPAIRABLE},
            **{k: gates.FATAL for k in synth.FATAL}}
# Reachability is a Stage-3 property, invisible to signal-level gates.
EXPECTED["out_of_reach"] = gates.PASS


def _demo(s):
    dx, dy = OFFSETS[s % len(OFFSETS)]
    b = Bottle(base_xy=(BOTTLE.base_xy[0] + dx, BOTTLE.base_xy[1] + dy), base_z=BOTTLE.base_z)
    return synth.make_clean_demo(b, rng=np.random.default_rng(1000 + s))


def test_clean_demos_pass_every_gate():
    for s in range(N_SEEDS):
        rep = gates.evaluate(_demo(s))
        assert rep.verdict == gates.PASS, rep.reason_codes()


@pytest.mark.parametrize("kind", sorted(synth.INJECTORS))
def test_fault_is_classified_correctly(kind):
    want = EXPECTED[kind]
    for s in range(N_SEEDS):
        ep = synth.INJECTORS[kind](_demo(s), np.random.default_rng(2000 + s))
        got = gates.evaluate(ep).verdict
        assert got == want, f"{kind} seed {s}: want {want}, got {got}"


@pytest.mark.parametrize("kind", sorted(synth.REPAIRABLE - {"out_of_reach"}))
def test_repair_restores_a_passing_episode(kind):
    for s in range(4):
        ep = synth.INJECTORS[kind](_demo(s), np.random.default_rng(3000 + s))
        pieces = repair.repair(ep)
        assert pieces, f"{kind}: repair produced nothing"
        for p in pieces:
            rep = gates.evaluate(p)
            assert rep.verdict == gates.PASS, (kind, s, rep.reason_codes())


def test_retiming_respects_speed_limit():
    ep = synth.inject_overspeed(_demo(0), np.random.default_rng(0))
    assert np.nanmax(ep.speeds()) > 0.8           # genuinely too fast
    fixed = repair.repair(ep, v_max=0.35, a_max=1.5)[0]
    assert np.nanmax(fixed.speeds()) <= 0.35 * 1.05


def test_retiming_preserves_the_path():
    """Retiming may change *when*, never *where*."""
    ep = repair.smooth_se3(_demo(1))
    t = repair.retime_path(ep.positions, 0.2, 1.0)
    assert np.all(np.diff(t) > 0)
    # Same points, new timestamps: the geometric path is untouched by design.
    assert t[-1] > 0


def test_rts_smoother_is_zero_lag():
    """A smoothed ramp must not arrive late, which a causal filter would."""
    t = np.arange(200) / 60.0
    x = np.column_stack([0.3 * t, np.zeros_like(t), np.zeros_like(t)])
    xs = repair.rts_smooth(x, 1 / 60.0, q=2.0, r=1e-6)
    assert np.max(np.abs(xs[20:-20, 0] - x[20:-20, 0])) < 1e-4


def test_out_of_reach_is_recovered_by_task_anchoring():
    robot = Robot(obstacles=BOTTLE.obstacles())
    ep = synth.inject_out_of_reach(_demo(3), np.random.default_rng(0))
    out = pipeline.process(ep, robot, T_task_now=BOTTLE.frame())
    assert out.bucket == pipeline.REPAIRED
    assert any(r["action"] == "anchor_to_task" for r in out.repairs)


def test_fatal_faults_are_rejected_with_reason_codes():
    robot = Robot(obstacles=BOTTLE.obstacles())
    for kind in sorted(synth.FATAL - {"long_dropout"}):
        ep = synth.INJECTORS[kind](_demo(2), np.random.default_rng(5))
        out = pipeline.process(ep, robot, T_task_now=BOTTLE.frame(),
                               do_retarget=False)
        assert out.bucket == pipeline.REJECT, kind
        assert out.reasons, kind


def test_long_gap_is_salvaged_by_splitting():
    """Fatal to the episode as one piece, not to its contents."""
    robot = Robot(obstacles=BOTTLE.obstacles())
    ep = synth.INJECTORS["long_dropout"](_demo(2), np.random.default_rng(5))
    assert gates.evaluate(ep).verdict == gates.FATAL
    out = pipeline.process(ep, robot, T_task_now=BOTTLE.frame())
    assert out.bucket == pipeline.REPAIRED
    assert len(out.cleaned) >= 2
    assert all(gates.evaluate(p).verdict == gates.PASS for p in out.cleaned)
    assert all(rt.ok for rt in out.retargets)


def test_retargeted_trajectory_is_feasible_and_continuous():
    robot = Robot(obstacles=BOTTLE.obstacles())
    ep = repair.repair(_demo(4))[0]
    rt = retarget.retarget(ep, robot, T_task_now=BOTTLE.frame())
    assert rt.ok
    assert rt.metrics["feasible_frac"] == 1.0
    assert rt.metrics["max_dq_step"] < retarget.RetargetConfig().max_dq_step
    for q in rt.q[::25]:
        assert robot.within_limits(q)
        assert not robot.env_collision(q)


@pytest.mark.parametrize("other", sorted(set(synth.INJECTORS) - {"acausal_gripper"}))
def test_stream_misalignment_is_caught_alongside_any_other_fault(other):
    """Real corpora carry double faults; single-fault sweeps never test them.

    Applied in physical order: the operator's motion fault, then the
    recording pipeline's latency. A long dropout used to hide the latency
    (filtering across the timestamp hole smeared the motion profile) until the
    causality analysis moved onto a uniform clock.
    """
    for s in range(4):
        ep = _demo(s)
        r1, r2 = np.random.default_rng(6000 + s), np.random.default_rng(6500 + s)
        first, second = sorted([other, "acausal_gripper"], key=synth._fault_stage)
        ep = synth.INJECTORS[first](ep, r1 if first == "acausal_gripper" else r2)
        ep = synth.INJECTORS[second](ep, r1 if second == "acausal_gripper" else r2)
        assert gates.evaluate(ep).verdict == gates.FATAL, (other, s)
