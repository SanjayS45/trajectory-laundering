"""Clean a corpus: the dataset-producing half of the project.

    .venv/bin/python run_pipeline.py --n 240          # synthetic stand-in corpus

Streams episodes through gates -> repair -> retarget and writes:

    results/cleaned_dataset/<episode_id>.npz   ACCEPT and REPAIRED episodes:
        cartesian times/poses/grip (cleaned), joint trajectory q and its
        retimed timestamps, and a JSON provenance string (repairs applied)
    results/manifest.parquet                   one row per input episode,
        every gate scalar, bucket, reject reasons, repairs, retarget metrics
    results/corpus_report.txt                  bucket counts, rejection
        histogram, repair histogram, throughput

The episode source is the only thing tied to synthetic data. Pointing this at
GenRobot means replacing ``episode_source`` with a generator that fetches a
shard, decodes it into ``Episode`` objects (setting ``meta['T_task']`` when the
recording has an object frame) and deletes the shard once yielded. Nothing
downstream changes. The corpus is 36.9 TB, so the fetch -> process -> write ->
discard loop is not an optimization; it is the only way the job fits on disk.
"""

import argparse
import collections
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from trajlaunder import pipeline, synth
from trajlaunder.robot import Robot
from trajlaunder.bottle import Bottle

OUT = "results"


def episode_source(n, seed):
    """Synthetic cap-unscrew demos: realistic fault mix, ~35% clean."""
    yield from synth.make_corpus(n_episodes=n, bottle=Bottle(base_xy=(0.55, 0.0), base_z=0.10),
                                 seed=seed, clean_fraction=0.35)


_ROBOT = None
_BOTTLE = None


def _init():
    global _ROBOT, _BOTTLE
    _BOTTLE = Bottle(base_xy=(0.55, 0.0), base_z=0.10)
    _ROBOT = Robot(obstacles=_BOTTLE.obstacles())


def _process(ep):
    t0 = time.time()
    out = pipeline.process(ep, _ROBOT, T_task_now=_BOTTLE.frame())
    row = out.manifest_row()
    row["true_faults"] = ";".join(f["kind"] for f in ep.meta.get("faults", []))
    row["seconds"] = time.time() - t0
    row["demo_seconds"] = ep.duration

    # One output file per kept fragment. Usually that is one; an episode
    # split on a long gap can yield several, each a valid demonstration piece.
    payloads = []
    if out.bucket != pipeline.REJECT:
        for j, (c, rt) in enumerate(zip(out.cleaned, out.retargets)):
            name = out.episode_id if len(out.cleaned) == 1 else c.episode_id
            payloads.append((name, dict(
                times=c.times, poses=c.poses, grip=c.grip,
                q=rt.q, q_times=rt.times,
                provenance=json.dumps({
                    "bucket": out.bucket,
                    "repairs": sorted({r["action"] for r in out.repairs}),
                    "tool_roll": rt.metrics["tool_roll"],
                    "fragment": f"{j + 1}/{len(out.cleaned)}",
                    "source_faults": row["true_faults"]}))))
    return out.episode_id, row, payloads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    ds_dir = os.path.join(OUT, "cleaned_dataset")
    os.makedirs(ds_dir, exist_ok=True)
    for f in os.listdir(ds_dir):
        os.remove(os.path.join(ds_dir, f))

    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for i, (eid, row, payloads) in enumerate(
                ex.map(_process, episode_source(a.n, a.seed), chunksize=2)):
            rows.append(row)
            for name, payload in payloads:
                np.savez_compressed(os.path.join(ds_dir, f"{name}.npz"),
                                    **payload)
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{a.n} episodes  ({time.time() - t0:.0f}s)",
                      flush=True)
    wall = time.time() - t0

    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(OUT, "manifest.parquet"), index=False)

    buckets = df["bucket"].value_counts()
    rej = collections.Counter()
    for r in df.loc[df.bucket == pipeline.REJECT, "reject_reasons"]:
        for code in str(r).split(";"):
            rej[code.split(":")[0] if code.startswith("unre") else code] += 1
    rep = collections.Counter()
    for r in df.loc[df.bucket != pipeline.REJECT, "repairs"]:
        for code in str(r).split(";"):
            if code:
                rep[code] += 1

    # Agreement with ground truth: did we reject exactly the episodes that
    # carry an unrecoverable fault?
    # "Should be rejected" = carries an unrecoverable fault. A long dropout is
    # excluded: the pipeline salvages it by splitting, which is the intent.
    unrecoverable = synth.FATAL - {"long_dropout"}
    fatal = df["true_faults"].apply(
        lambda s: any(k in unrecoverable for k in str(s).split(";") if k))
    rejected = df["bucket"] == pipeline.REJECT
    tp = int((fatal & rejected).sum())
    fn = int((fatal & ~rejected).sum())
    fp = int((~fatal & rejected).sum())
    tn = int((~fatal & ~rejected).sum())

    demo_h = df["demo_seconds"].sum() / 3600
    lines = [
        f"Corpus: {len(df)} episodes, {demo_h * 60:.1f} min of demonstration",
        f"Wall time {wall:.0f}s on {a.workers} workers  ->  "
        f"{len(df) / wall * 3600:.0f} episodes/hour, "
        f"{demo_h / (wall / 3600):.1f} demo-hours per wall-hour",
        "",
        "Buckets",
        *[f"  {k:9s} {v:4d}  ({100 * v / len(df):.1f}%)" for k, v in buckets.items()],
        "",
        "Rejection reasons (an episode can carry several)",
        *[f"  {k:28s} {v:4d}" for k, v in rej.most_common()],
        "",
        "Repairs applied to kept episodes",
        *[f"  {k:28s} {v:4d}" for k, v in rep.most_common()],
        "",
        "Reject decision vs ground truth (unrecoverable fault present?)",
        f"  correctly rejected   {tp:4d}     wrongly kept     {fn:4d}",
        f"  wrongly rejected     {fp:4d}     correctly kept   {tn:4d}",
        f"  precision {tp / max(tp + fp, 1):.3f}   recall {tp / max(tp + fn, 1):.3f}",
        "",
        f"Cleaned episodes written: {len(os.listdir(ds_dir))} -> {ds_dir}/",
    ]
    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(OUT, "corpus_report.txt"), "w") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
