"""The Jenga benchmark: what is each pipeline stage worth, measured in physics?

Every demonstration is executed under four conditions on an identical simulated
tower:

    A  RAW        stream the recorded poses straight through IK
    B  FILTERED   Stage 1-2: gates reject the unfixable, repair the rest,
                  then stream through IK
    C  FULL       Stage 1-3: as B, plus task-frame anchoring, environment-aware
                  branch selection, tool-roll relaxation and joint retiming
    D  FULL+ABORT as C, plus the online layer: retract if joint tracking error
                  (contact-force proxy) or neighbouring-block motion trips
    A2 RAW+ABORT  raw replay with the same online layer -- isolates whether a
                  reactive safety net can substitute for cleaning the data

The corpus is balanced: K episodes per fault type plus K clean, each aimed at a
block the risk ranker would actually choose. Balance matters more than size
here -- a corpus drawn from realistic fault frequencies would be dominated by
the common faults and say almost nothing about the rare, dangerous ones.

Outcomes per (episode, condition):
    rejected   -- never executed (the pipeline declined it)
    success    -- target pushed >= 25 mm, tower intact
    safe_fail  -- executed, tower intact, but target not extracted
    collapse   -- executed and the tower was disturbed beyond tolerance
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

from . import gates, pipeline, synth
from .robot import Robot
from .tower import Tower

CONDITIONS = ("A_raw", "A2_raw_abort", "B_filtered", "C_full",
              "D_full_abort")


@dataclass
class Trial:
    episode_id: str
    fault: str
    target: tuple
    condition: str
    outcome: str
    reasons: str = ""
    target_disp_mm: float = 0.0
    neighbour_disp_mm: float = 0.0
    max_tilt_deg: float = 0.0
    max_track_err: float = 0.0
    rms_tcp_err_mm: float = 0.0
    unintended_contacts: int = 0
    aborted: bool = False
    max_rate_lag: float = 0.0
    sim_s: float = 0.0


def make_benchmark(k: int = 4, seed: int = 2026):
    """Balanced corpus: k clean + k of every fault type, on ranked targets."""
    tower = Tower()
    # The planner's preferred targets: centre blocks of the middle layers.
    targets = [tower.block(layer, 1) for layer in range(3, 9)]
    rng = np.random.default_rng(seed)
    kinds = ["clean"] + list(synth.INJECTORS)
    eps = []
    for kind in kinds:
        for j in range(k):
            b = targets[int(rng.integers(len(targets)))]
            ep = synth.make_clean_demo(
                b, tower, episode_id=f"{kind}_{j}",
                rng=np.random.default_rng(int(rng.integers(1 << 30))))
            if kind != "clean":
                ep = synth.INJECTORS[kind](
                    ep, np.random.default_rng(int(rng.integers(1 << 30))))
            ep.meta["label"] = kind
            eps.append(ep)
    return eps


def _score(ep, cond, res, reasons="") -> Trial:
    if res is None:
        return Trial(ep.episode_id, ep.meta["label"], ep.meta["block"], cond,
                     "rejected", reasons)
    if res.collapsed:
        outcome = "collapse"
    elif res.success:
        outcome = "success"
    else:
        outcome = "safe_fail"
    return Trial(ep.episode_id, ep.meta["label"], ep.meta["block"], cond,
                 outcome, reasons,
                 target_disp_mm=res.target_disp * 1e3,
                 neighbour_disp_mm=res.max_neighbour_disp * 1e3,
                 max_tilt_deg=res.max_tilt_deg,
                 max_track_err=res.max_track_err,
                 rms_tcp_err_mm=res.rms_tcp_err * 1e3,
                 unintended_contacts=res.unintended_contacts,
                 aborted=res.aborted,
                 max_rate_lag=float(res.detail.get("max_rate_lag", 0.0)),
                 sim_s=res.duration)


# Worker state: one simulator per process, compiled once.
_SIM = None


def _worker_init():
    global _SIM
    from .simulate import JengaSim
    tower = Tower()
    _SIM = JengaSim(Robot(obstacles=tower.obstacles()), tower)


def run_episode(ep) -> list:
    """All four conditions for one episode. Runs inside a worker process."""
    sim = _SIM
    tower = sim.tower
    robot = sim.robot
    target = tuple(ep.meta["block"])
    trials = []

    # A -- raw. A2 -- raw with the online abort layer: can a reactive safety
    # net stand in for cleaning the data?
    q, t = pipeline.naive_ik(ep, robot)
    trials.append(_score(ep, "A_raw", sim.run(q, t, target)))
    trials.append(_score(ep, "A2_raw_abort",
                         sim.run(q, t, target, abort=True)))

    # B -- filtered (gates + repair), naive streaming IK, no Stage 3.
    rep = gates.evaluate(ep)
    if rep.verdict == gates.FATAL:
        trials.append(_score(ep, "B_filtered", None,
                             ";".join(r.name for r in rep.results
                                      if r.verdict == gates.FATAL)))
    else:
        o = pipeline.process(ep, robot, do_retarget=False)
        if o.bucket == pipeline.REJECT:
            trials.append(_score(ep, "B_filtered", None, ";".join(o.reasons)))
        else:
            q, t = pipeline.naive_ik(o.cleaned[0], robot)
            trials.append(_score(ep, "B_filtered", sim.run(q, t, target)))

    # C and D -- full pipeline, same trajectory, with and without abort.
    o = pipeline.process(ep, robot, T_task_now=tower.frame())
    if o.bucket != pipeline.REJECT and len(o.cleaned) > 1:
        # Salvaged by splitting on a long gap. The fragments are valid data
        # for the cleaned dataset, but no single one is the whole
        # demonstration, so there is nothing meaningful to replay here.
        why = f"split_into_{len(o.cleaned)}_fragments"
        trials.append(_score(ep, "C_full", None, why))
        trials.append(_score(ep, "D_full_abort", None, why))
        return trials
    if o.bucket == pipeline.REJECT:
        why = ";".join(o.reasons)
        trials.append(_score(ep, "C_full", None, why))
        trials.append(_score(ep, "D_full_abort", None, why))
    else:
        rt = next(r for r in o.retargets if r.ok)
        trials.append(_score(ep, "C_full", sim.run(rt.q, rt.times, target)))
        trials.append(_score(ep, "D_full_abort",
                             sim.run(rt.q, rt.times, target, abort=True)))
    return trials


def run_benchmark(k: int = 4, workers: int | None = None, seed: int = 2026,
                  out_dir: str = "results", log=print):
    eps = make_benchmark(k, seed)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    log(f"benchmark: {len(eps)} episodes x {len(CONDITIONS)} conditions "
        f"on {workers} workers")
    t0 = time.time()
    trials = []
    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_worker_init) as ex:
        for i, res in enumerate(ex.map(run_episode, eps)):
            trials.extend(res)
            log(f"  [{i + 1:3d}/{len(eps)}] {eps[i].episode_id:24s} "
                + "  ".join(f"{tr.condition.split('_')[0]}:{tr.outcome}"
                            for tr in res))
    log(f"done in {time.time() - t0:.0f}s")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ablation_trials.json"), "w") as f:
        json.dump([asdict(t) for t in trials], f, indent=1, default=list)
    return trials


# ----------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------

def summarize(trials) -> dict:
    out = {}
    for c in CONDITIONS:
        ts = [t for t in trials if t.condition == c]
        n = len(ts)
        cnt = {k: sum(t.outcome == k for t in ts)
               for k in ("success", "collapse", "safe_fail", "rejected")}
        executed = [t for t in ts if t.outcome != "rejected"]
        out[c] = {
            "n": n, **cnt,
            "executed": len(executed),
            "success_rate_total": cnt["success"] / n if n else 0.0,
            "collapse_rate_total": cnt["collapse"] / n if n else 0.0,
            "success_rate_executed":
                cnt["success"] / len(executed) if executed else 0.0,
            "collapse_rate_executed":
                cnt["collapse"] / len(executed) if executed else 0.0,
            "aborts": sum(t.aborted for t in ts),
            "eps_with_unintended_contact":
                sum(t.unintended_contacts > 0 for t in executed),
            "median_tcp_err_mm": float(np.median(
                [t.rms_tcp_err_mm for t in executed])) if executed else 0.0,
            "false_rejects": sum(t.outcome == "rejected" and t.fault == "clean"
                                 for t in ts),
        }
    return out


def per_fault(trials) -> dict:
    table = {}
    for t in trials:
        table.setdefault(t.fault, {}).setdefault(t.condition, []).append(
            t.outcome)
    return table


SYMBOL = {"success": "S", "collapse": "X", "safe_fail": "f", "rejected": "-"}


def format_report(trials) -> str:
    s = summarize(trials)
    lines = []
    lines.append("Outcome counts per condition "
                 "(S success, X collapse, f safe-fail, - rejected)\n")
    hdr = (f"{'condition':14s} {'n':>3s} {'succ':>5s} {'coll':>5s} "
           f"{'safe':>5s} {'rej':>4s} | {'succ%tot':>8s} {'coll%tot':>8s} "
           f"{'succ%exe':>8s} {'coll%exe':>8s} {'abort':>5s} "
           f"{'cntct':>5s} {'tcp_mm':>6s}")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for c in CONDITIONS:
        r = s[c]
        lines.append(
            f"{c:14s} {r['n']:3d} {r['success']:5d} {r['collapse']:5d} "
            f"{r['safe_fail']:5d} {r['rejected']:4d} | "
            f"{100 * r['success_rate_total']:7.1f}% "
            f"{100 * r['collapse_rate_total']:7.1f}% "
            f"{100 * r['success_rate_executed']:7.1f}% "
            f"{100 * r['collapse_rate_executed']:7.1f}% "
            f"{r['aborts']:5d} {r['eps_with_unintended_contact']:5d} "
            f"{r['median_tcp_err_mm']:6.2f}")
    lines.append("")
    lines.append("Per fault type (one symbol per episode)\n")
    pf = per_fault(trials)
    lines.append(f"{'fault':22s} " + " ".join(f"{c:>13s}" for c in CONDITIONS))
    for fault in ["clean"] + list(synth.INJECTORS):
        if fault not in pf:
            continue
        row = [f"{fault:22s}"]
        for c in CONDITIONS:
            row.append(f"{''.join(SYMBOL[o] for o in pf[fault].get(c, [])):>13s}")
        lines.append(" ".join(row))
    return "\n".join(lines)
