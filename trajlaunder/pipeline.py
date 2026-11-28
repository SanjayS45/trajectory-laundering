"""Stage 4 -- orchestration and emission.

Runs one episode through gates -> repair -> re-gate -> retarget and files it
into exactly one bucket:

    ACCEPT    passed every gate untouched (and retargeted cleanly)
    REPAIRED  passed after Stage 2/3 intervention, with the repairs listed
    REJECT    with a machine-readable reason code

Every episode yields a manifest row carrying every gate scalar, so the rejection
*reasons* across a corpus are an output in their own right: they tell the data
collection team what is going wrong upstream, not merely what to throw away.

This module also provides the naive replay used as the ablation baseline, so
the "raw" condition shares every line of code with the real pipeline except the
stages being ablated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import gates, repair, retarget
from .episode import Episode
from .robot import Robot

ACCEPT, REPAIRED, REJECT = "ACCEPT", "REPAIRED", "REJECT"


@dataclass
class Outcome:
    episode_id: str
    bucket: str
    reasons: list
    gate_before: gates.GateReport
    gate_after: list = field(default_factory=list)   # one per sub-episode
    cleaned: list = field(default_factory=list)      # repaired sub-episodes
    retargets: list = field(default_factory=list)    # one per sub-episode
    repairs: list = field(default_factory=list)

    def manifest_row(self) -> dict:
        row = self.gate_before.as_row()
        row["bucket"] = self.bucket
        row["reject_reasons"] = ";".join(self.reasons)
        # Substantive repairs only. SE(3) smoothing runs on every kept episode
        # and a retime that did not slow anything down changes nothing, so
        # listing them would bury the repairs that actually mattered. The full
        # list, bookkeeping included, stays in the per-episode provenance.
        row["repairs"] = ";".join(sorted({
            r["action"] for r in self.repairs
            if r["action"] != "smooth_se3"
            and not (r["action"] == "retime" and r.get("stretch", 1) <= 1.02)}))
        row["n_subepisodes"] = len(self.cleaned)
        if self.retargets:
            rt = self.retargets[0]
            row["feasible_frac"] = rt.metrics["feasible_frac"]
            row["min_manipulability"] = rt.metrics["min_manipulability"]
            row["max_condition"] = rt.metrics["max_condition"]
            row["n_relaxed"] = rt.metrics["n_relaxed"]
        return row


def process(ep: Episode, robot: Robot | None = None,
            th: gates.Thresholds | None = None,
            T_task_now: np.ndarray | None = None,
            do_retarget: bool = True) -> Outcome:
    """Run the full pipeline on one episode."""
    robot = robot or Robot()
    th = th or gates.Thresholds()

    before = gates.evaluate(ep, th)
    if before.verdict == gates.FATAL:
        fatal = [r.name for r in before.results if r.verdict == gates.FATAL]
        # A gap too long to bridge is fatal to the episode *as one piece*, not
        # to its contents: either side of the hole is still valid data. So a
        # long gap, alone, routes to Stage 2, which splits on it and salvages
        # the fragments. Any other fatal fault still rejects outright.
        if not set(fatal) <= {"timestamp_gap"}:
            return Outcome(ep.episode_id, REJECT, fatal, before)

    # Clean data goes through Stage 2 as well. Despiking and gap handling are
    # no-ops on it, and the retiming pass guarantees the output schedule is
    # safe for the robot rather than merely plausible for a human.
    pieces = repair.repair(ep, th)

    if not pieces:
        return Outcome(ep.episode_id, REJECT, ["too_short_after_split"], before)

    after = [gates.evaluate(p, th) for p in pieces]
    survivors = [(p, a) for p, a in zip(pieces, after)
                 if a.verdict == gates.PASS]
    if not survivors:
        still = sorted({c for a in after for c in a.reason_codes()})
        return Outcome(ep.episode_id, REJECT,
                       ["unrepairable:" + ",".join(still)], before, after)

    cleaned = [p for p, _ in survivors]
    repairs = [r for p in cleaned for r in p.meta.get("repairs", [])]

    rts = []
    if do_retarget:
        for p in cleaned:
            rts.append(retarget.retarget(p, robot, T_task_now=T_task_now))
        ok = [rt for rt in rts if rt.ok]
        # Keep only the fragments that retargeted, paired with their solution.
        keep = [(p, rt) for p, rt in zip(cleaned, rts) if rt.ok]
        if keep:
            cleaned = [p for p, _ in keep]
            rts = [rt for _, rt in keep]
        if not ok:
            reasons = sorted({k for rt in rts
                              for k in rt.metrics["violations"]})
            return Outcome(ep.episode_id, REJECT,
                           ["unreachable:" + ",".join(reasons)], before, after,
                           cleaned, rts, repairs)
        repairs += [{"action": "relax_tool_roll"}
                    for rt in ok if rt.metrics["n_relaxed"] > 0
                    or abs(rt.metrics["tool_roll"]) > 1e-9]
        repairs += [{"action": "anchor_to_task",
                     "shift_m": rt.metrics["anchor_shift_m"]}
                    for rt in ok if rt.metrics["anchor_shift_m"] > 0.01]

    # ACCEPT only if nothing substantive was done. Normalizing and a retime
    # that did not slow anything down are bookkeeping, not repairs.
    substantive = [r for r in repairs
                   if r["action"] not in ("retime", "smooth_se3")
                   or (r["action"] == "retime" and r.get("stretch", 1) > 1.02)]
    if before.verdict == gates.PASS and not substantive:
        bucket = ACCEPT
    else:
        bucket = REPAIRED
    return Outcome(ep.episode_id, bucket, [], before, after, cleaned, rts,
                   repairs)


# ----------------------------------------------------------------------
# Ablation baseline: naive replay
# ----------------------------------------------------------------------

def naive_ik(ep: Episode, robot: Robot):
    """What a pipeline-free replay does: stream the poses through IK.

    Sequential damped-least-squares IK seeded from the previous solution, with
    no feasibility checks, no environment awareness, no relaxation, no
    retiming. Whatever the solver returns is commanded -- including its best
    effort on unreachable targets. Non-monotonic timestamps are flattened with
    a running maximum, as a streaming controller would simply play samples in
    arrival order.

    For fairness the *first* configuration is chosen with the same branch
    selection the full pipeline uses; the ablation should measure the effect of
    the pipeline's stages, not punish the baseline for a bad initial seed.
    """
    probe = robot
    branches = retarget._candidate_branches(probe, ep.poses[0],
                                            retarget.RetargetConfig())
    q = branches[0]
    qs = np.zeros((len(ep), robot.n))
    for i, T in enumerate(ep.poses):
        q, _, _ = robot.ik(T, q, max_iters=60)
        qs[i] = q
    t = np.maximum.accumulate(np.nan_to_num(ep.times, nan=0.0))
    # Strictly increasing for interpolation; duplicates get a microsecond.
    t = t + np.arange(len(t)) * 1e-6
    return qs, t - t[0]
