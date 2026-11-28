"""Risk-ranking experiment and demo videos.

    .venv/bin/python make_media.py

1. Risk-ranking validation: a clean demonstration on every candidate block,
   through the full pipeline, executed in sim. Does the ranker's preference for
   centre blocks show up in physics?
2. Videos (./media): a clean full-pipeline push, plus side-by-side raw-vs-full
   comparisons for fault types where the benchmark shows the pipeline changing
   the outcome. Showcase episodes are taken from results/ablation_trials.json,
   so the videos depict measured runs, not cherry-picked ones.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from trajlaunder import ablation, pipeline, repair, retarget, synth
from trajlaunder.robot import Robot
from trajlaunder.simulate import JengaSim, save_video
from trajlaunder.tower import Tower, risk_score

TOWER = Tower()


# ----------------------------------------------------------------------
# 1. Risk ranking
# ----------------------------------------------------------------------

def _risk_trial(args):
    layer, slot, seed = args
    tower = Tower()
    robot = Robot(obstacles=tower.obstacles())
    sim = JengaSim(robot, tower)
    b = tower.block(layer, slot)
    ep = synth.make_clean_demo(b, tower, rng=np.random.default_rng(seed))
    out = pipeline.process(ep, robot, T_task_now=tower.frame())
    if out.bucket == pipeline.REJECT:
        return dict(layer=layer, slot=slot, outcome="rejected",
                    risk=risk_score(b, tower))
    rt = next(r for r in out.retargets if r.ok)
    res = sim.run(rt.q, rt.times, (layer, slot))
    outcome = ("collapse" if res.collapsed else
               "success" if res.success else "safe_fail")
    return dict(layer=layer, slot=slot, outcome=outcome,
                risk=risk_score(b, tower),
                neighbour_mm=res.max_neighbour_disp * 1e3,
                tilt_deg=res.max_tilt_deg)


def risk_experiment(workers=max(1, (os.cpu_count() or 2) - 1)):
    jobs = [(b.layer, b.slot, 500 + i)
            for i, b in enumerate(TOWER.blocks()) if 2 <= b.layer < 9]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_risk_trial, jobs))
    lines = ["Risk-ranking validation: one clean demo per candidate block, "
             "full pipeline, simulated\n",
             f"{'block':>8s} {'risk':>6s} {'outcome':>10s} "
             f"{'neigh_mm':>9s} {'tilt':>6s}"]
    for r in sorted(rows, key=lambda r: r["risk"]):
        lines.append(f"  ({r['layer']},{r['slot']}) {r['risk']:6.2f} "
                     f"{r['outcome']:>10s} {r.get('neighbour_mm', 0):9.1f} "
                     f"{r.get('tilt_deg', 0):6.1f}")
    lines.append("")
    for name, sel in (("centre (slot 1)", lambda r: r["slot"] == 1),
                      ("edge (slots 0,2)", lambda r: r["slot"] != 1)):
        g = [r for r in rows if sel(r)]
        ok = sum(r["outcome"] == "success" for r in g)
        col = sum(r["outcome"] == "collapse" for r in g)
        lines.append(f"{name:18s} success {ok}/{len(g)}   collapse {col}/{len(g)}")
    text = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    with open("results/risk_ranking.txt", "w") as f:
        f.write(text + "\n")
    with open("results/risk_ranking.json", "w") as f:
        json.dump(rows, f, indent=1)
    return text


# ----------------------------------------------------------------------
# 2. Videos
# ----------------------------------------------------------------------

def _font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/System/Library/Fonts/Helvetica.ttc",
                 "/Library/Fonts/Arial.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def caption(frame, title, sub="", colour=(255, 255, 255)):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 50], fill=(18, 20, 26))
    d.text((12, 6), title, font=_font(20), fill=colour)
    if sub:
        d.text((12, 30), sub, font=_font(13), fill=(190, 195, 205))
    return np.asarray(img)


def _render(sim, q, t, target, abort=False):
    return sim.run(q, t, target, abort=abort, record=True, camera="closeup")


def _verdict(res):
    if res.collapsed:
        return "TOWER COLLAPSED", (255, 110, 100)
    if res.success:
        return f"EXTRACTED {res.target_disp * 1e3:.0f} mm, tower intact", \
            (120, 230, 140)
    return "no extraction, tower intact", (240, 210, 120)


def side_by_side(fault, ep, sim, robot):
    target = tuple(ep.meta["block"])
    q, t = pipeline.naive_ik(ep, robot)
    raw = _render(sim, q, t, target)
    out = pipeline.process(ep, robot, T_task_now=TOWER.frame())
    if out.bucket == pipeline.REJECT:
        return None
    rt = next(r for r in out.retargets if r.ok)
    full = _render(sim, rt.q, rt.times, target)

    n = max(len(raw.frames), len(full.frames))
    pad = lambda fs: fs + [fs[-1]] * (n - len(fs))
    vr, cr = _verdict(raw)
    vf, cf = _verdict(full)
    frames = []
    for i, (a, b) in enumerate(zip(pad(raw.frames), pad(full.frames))):
        end = i > n - 45                     # verdict for the final 1.5 s
        a = caption(a, f"RAW replay  [{fault}]",
                    vr if end else "recorded poses -> IK",
                    cr if end else (255, 255, 255))
        b = caption(b, "FULL pipeline",
                    vf if end else "gates -> repair -> retarget",
                    cf if end else (255, 255, 255))
        frames.append(np.concatenate([a, np.full((a.shape[0], 8, 3), 18,
                                                 np.uint8), b], axis=1))
    path = save_video(frames, f"media/{fault}_raw_vs_full.mp4")
    return path, vr, vf


def make_videos():
    os.makedirs("media", exist_ok=True)
    robot = Robot(obstacles=TOWER.obstacles())
    sim = JengaSim(robot, TOWER)
    made = []

    # Clean, full pipeline.
    b = TOWER.block(7, 1)
    ep = synth.make_clean_demo(b, TOWER, rng=np.random.default_rng(11))
    out = pipeline.process(ep, robot, T_task_now=TOWER.frame())
    rt = next(r for r in out.retargets if r.ok)
    res = _render(sim, rt.q, rt.times, (7, 1))
    v, c = _verdict(res)
    frames = [caption(f, "Full pipeline: clean UMI demo, block (7,1)",
                      v if i > len(res.frames) - 45 else
                      "two-probe push, risk-ranked centre block", c)
              for i, f in enumerate(res.frames)]
    made.append(save_video(frames, "media/clean_full_pipeline.mp4"))

    # Comparisons drawn from the benchmark's measured outcomes.
    path = "results/ablation_trials.json"
    if os.path.exists(path):
        trials = json.load(open(path))
        by = {}
        for t in trials:
            by.setdefault(t["episode_id"], {})[t["condition"]] = t["outcome"]
        # Rebuild the exact benchmark episodes. k must match the run: episodes
        # are drawn from one RNG stream, so a different k yields different
        # demos under the same IDs and the videos would show the wrong runs.
        k = len({t["episode_id"] for t in trials if t["fault"] == "clean"})
        eps = {e.episode_id: e for e in ablation.make_benchmark(k=k)}
        done = set()
        for eid, oc in by.items():
            fault = eid.rsplit("_", 1)[0]
            if fault in done or fault == "clean":
                continue
            if oc.get("A_raw") in ("collapse", "safe_fail") and \
                    oc.get("C_full") == "success":
                r = side_by_side(fault, eps[eid], sim, robot)
                if r:
                    made.append(r[0])
                    done.add(fault)
    return made


if __name__ == "__main__":
    print(risk_experiment())
    print()
    for p in make_videos():
        print("wrote", p)
