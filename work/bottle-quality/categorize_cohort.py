"""Publish a categorized, browsable summary of a finished filter_cohort.py run.

Usage: python categorize_cohort.py COHORT_DIR OUT_DIR

COHORT_DIR is the --out directory of filter_cohort.py after report_dataset.py and
verify_filtered.py have run. OUT_DIR receives small, git-friendly files only:
the cohort tables, one CSV per category, every review event, and each session's
audit.json, segments.csv and screen.json grouped by device. The large per-sample
poses.csv and timeline.csv files are not copied.
"""

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "umi-demo"))
from clip_screen import report as write_clip_report
from clip_results import write_report as write_clip_results
from cohort_status import add_screen_options, configured_screen, write_status

# Quality tiers by share of hand-position samples withheld for review. These
# cut points are a presentation choice, not filter thresholds.
TIERS = [
    ("1-clean", "Clean", "Every hand-position sample kept"),
    ("2-minor", "Minor", "Under 1% of samples withheld"),
    ("3-moderate", "Moderate", "1% to 10% withheld"),
    ("4-heavy", "Heavy", "Over 10% withheld, some kept"),
    ("5-all-withheld", "All withheld", "No sample kept"),
    ("6-failed", "Failed", "Input error, not filtered"),
]
TASKS = [
    ("bottle_candidate", "Bottle candidate", "Narration matches the bottle task"),
    ("unknown", "Unclear task", "Narration missing or ambiguous"),
    ("other_task_candidate", "Other task candidate", "Narration suggests a different task"),
]
EXTRA = ["device", "withheld_pct", "quality_tier", "replay_ready"]


def tier(row):
    if row["filter_status"] != "filtered":
        return "6-failed"
    kept, est, held = (int(row[k]) for k in ("kept", "interpolated", "withheld_for_review"))
    total = kept + est + held
    if held == 0:
        return "1-clean"
    if kept + est == 0:
        return "5-all-withheld"
    share = held / total
    return "2-minor" if share < 0.01 else "3-moderate" if share <= 0.10 else "4-heavy"


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def table(header, rows):
    def numeric(i):
        cells = [str(r[i]).replace(",", "").rstrip("%") for r in rows]
        try:
            return all(float(c) == float(c) for c in cells)
        except ValueError:
            return False
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---:" if numeric(i) else "---" for i in range(len(header))) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    add_screen_options(parser)
    parser.add_argument("--clip-probes", action="append", type=Path, default=[])
    args = parser.parse_args()
    src, dest = args.source, args.destination
    screen = configured_screen(args)
    for name in ("per-recording.csv", "summary.json", "verified-exports.csv", "report.html"):
        if not (src / name).is_file():
            sys.exit(f"Missing {src / name}; run report_dataset.py and verify_filtered.py first")
    if src.resolve().is_relative_to(dest.resolve()):
        parser.error("Output must be separate from the source cohort")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        publish(src, stage, args, screen)
        previous = Path(tmp) / "previous"
        if dest.exists():
            dest.rename(previous)
        try:
            stage.rename(dest)
        except OSError:
            if previous.exists():
                previous.rename(dest)
            raise
    print(f"Published {dest}")


def publish(src, dest, args, screen):
    with (src / "per-recording.csv").open() as f:
        rows = list(csv.DictReader(f))
    base = list(rows[0].keys())
    for r in rows:
        r["device"] = r["session"].split("_")[0]
        if r["filter_status"] == "filtered":
            total = sum(int(r[k]) for k in ("kept", "interpolated", "withheld_for_review"))
            r["withheld_pct"] = f"{100 * int(r['withheld_for_review']) / total:.3f}"
        else:
            r["withheld_pct"] = ""
        r["quality_tier"] = tier(r)
        r["replay_ready"] = str(r["quality_tier"] in ("1-clean", "2-minor")
                                and r["task_hint"] == "bottle_candidate"
                                and r["timeline_exported"] == "True")
    fields = base + EXTRA
    write_csv(dest / "recordings.csv", rows, fields)
    write_status(dest / "recordings.csv", dest / "retargeting.csv", args.run,
                 [src, *args.exports], screen, args.driver_report)
    for name in ("summary.json", "verified-exports.csv", "report.html", "per-recording.csv"):
        shutil.copy2(src / name, dest / name)

    # One CSV per category.
    for key, _, _ in TIERS:
        write_csv(dest / "by-quality" / f"{key}.csv", [r for r in rows if r["quality_tier"] == key], fields)
    for key, _, _ in TASKS:
        write_csv(dest / "by-task" / f"{key}.csv", [r for r in rows if r["task_hint"] == key], fields)
    devices = sorted({r["device"] for r in rows})
    for d in devices:
        write_csv(dest / "by-device" / f"{d}.csv", [r for r in rows if r["device"] == d], fields)
    ready = [r for r in rows if r["replay_ready"] == "True"]
    write_csv(dest / "replay-ready.csv", ready, fields)
    no_timeline = [r for r in rows if r["filter_status"] == "filtered" and r["timeline_exported"] != "True"]
    write_csv(dest / "sensor-alignment-warnings.csv", no_timeline, fields)

    # Every review or repair decision across the cohort, plus per-session files.
    events, kinds, kind_time = [], Counter(), defaultdict(float)
    by_session = {r["session"]: r for r in rows}
    for r in rows:
        folder = src / r["session"]
        if r["filter_status"] != "filtered":
            err = src / f"{r['session']}.error.json"
            if err.exists():
                out = dest / "sessions" / r["device"]
                out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(err, out / err.name)
            continue
        out = dest / "sessions" / r["device"] / r["session"]
        out.mkdir(parents=True, exist_ok=True)
        for name in ("audit.json", "segments.csv", "screen.json"):
            shutil.copy2(folder / name, out / name)
        for e in json.loads((folder / "audit.json").read_text()).get("events", []):
            e = dict(e, device=r["device"], task_hint=r["task_hint"],
                     duration_s=f"{e['end_s'] - e['start_s']:.6f}")
            events.append(e)
            kinds[(e["kind"], e["decision"])] += 1
            kind_time[(e["kind"], e["decision"])] += e["end_s"] - e["start_s"]
    write_csv(dest / "review-events.csv", events,
              ["session", "device", "task_hint", "hand", "kind", "decision", "reason",
               "start_s", "end_s", "duration_s", "start_ns", "end_ns", "estimated_samples"])

    write_clip_report(dest, dest)
    write_clip_results(dest, args.clip_probes, dest / "clip-retargeting.csv", dest / "clip-probes.csv")

    # README.
    s = json.loads((src / "summary.json").read_text())
    hs = s["hand_samples"]
    total = sum(hs.values())
    filtered = [r for r in rows if r["filter_status"] == "filtered"]
    hours = sum(float(r["duration_s"]) for r in filtered) / 3600
    tcount = Counter(r["quality_tier"] for r in rows)
    pcts = sorted(float(r["withheld_pct"]) for r in filtered)
    pick = lambda q: pcts[min(len(pcts) - 1, int(q * len(pcts)))]
    worst = sorted((r for r in filtered if r["quality_tier"] == "4-heavy"),
                   key=lambda r: -float(r["withheld_pct"]))[:10]
    link = lambda path, text: f"[{text}]({path})"

    md = [f"# Full C106a cohort: filter results",
          "",
          f"Every recording in the [generation-pinned inventory](../filtering-checkpoint/mcap-inventory.json) "
          f"was run through `filter_cohort.py`, resuming from the 18-session checkpoint. "
          f"**{s['filtered']:,} of {s['recordings']:,} recordings were filtered and all {s['filtered']:,} "
          f"passed the export check; {s['input_errors']} failed on input; none are pending.** "
          f"The filtered recordings cover {hours:.1f} hours.",
          "",
          "## Can the HexFellow reproduce the recording?",
          "",
          "The [per-recording retargeting report](retargeting.csv) checks the full bimanual path for every task. "
          "It gives the source decision, the outcome of inverse kinematics (IK) at the reference placement, and any task simulation or driver results. "
          "A source block applies to the full path as exported. Continuous portions may still be usable. "
          "Untested means the required evidence was unavailable. [How to run and interpret the checks](../../work/umi-demo/RETARGETING.md)",
          "",
          "The [clip screen](clip-screen.csv) counts uninterrupted paired-hand position intervals and "
          "distinguishes complete paths, partial candidates, missing inputs and recordings with no paired motion. "
          "[Candidate start and end times](candidate-intervals.csv) use the recording clock. "
          "The [clip retargeting results](clip-retargeting.csv) identify a passing interval per recording when available.",
          "",
          "## Hand-position samples",
          "",
          table(["Decision", "Samples", "Share"],
                [["Kept (raw tracker XYZ)", f"{hs['kept']:,}", f"{100*hs['kept']/total:.2f}%"],
                 ["Interpolated", f"{hs['interpolated']:,}", f"{100*hs['interpolated']/total:.4f}%"],
                 ["Withheld for review", f"{hs['withheld_for_review']:,}", f"{100*hs['withheld_for_review']/total:.2f}%"]]),
          "",
          "A withheld sample is one the filter would not vouch for. Its candidate XYZ is blank in "
          "`timeline.csv` and `poses.csv`. It is not necessarily wrong: a genuine fast movement can trip "
          "the step detector. Kept means no check fired, not that the position was independently confirmed.",
          "",
          f"Withheld share per recording: median {pick(0.5):.3f}%, 90th percentile {pick(0.9):.2f}%, "
          f"99th percentile {pick(0.99):.1f}%.",
          "",
          "## Recordings by quality",
          "",
          "Tiers group recordings by their share of withheld samples. The cut points are for browsing, "
          "not filter thresholds.",
          "",
          table(["Tier", "Meaning", "Recordings", "List"],
                [[label, desc, tcount[k], link(f"by-quality/{k}.csv", f"{k}.csv")] for k, label, desc in TIERS]),
          "",
          "## Recordings by task (from narration)",
          "",
          table(["Task", "Meaning", "Recordings", "List"],
                [[label, desc, sum(r["task_hint"] == k for r in rows), link(f"by-task/{k}.csv", f"{k}.csv")]
                 for k, label, desc in TASKS]),
          "",
          "Speech screening is a hint. Confirm task labels against wrist video before counting cohort coverage.",
          "",
          "## Quality tier by task",
          "",
          table(["Tier"] + [t[1] for t in TASKS] + ["Failed / no label"],
                [[label] + [sum(r["quality_tier"] == k and r["task_hint"] == t for r in rows) for t, _, _ in TASKS]
                 + [sum(r["quality_tier"] == k and r["task_hint"] not in {t for t, _, _ in TASKS} for r in rows)]
                 for k, label, _ in TIERS]),
          "",
          "## Quality tier by device",
          "",
          table(["Device"] + [t[1] for t in TIERS] + ["Total", "List"],
                [[d] + [sum(r["device"] == d and r["quality_tier"] == k for r in rows) for k, _, _ in TIERS]
                 + [sum(r["device"] == d for r in rows), link(f"by-device/{d}.csv", f"{d}.csv")] for d in devices]),
          "",
          "## Shortlists",
          "",
          f"- {link('replay-ready.csv', 'Bottle source-quality shortlist')} ({len(ready)}): bottle candidate, clean or minor tier, "
          "and a joined sensor timeline. A starting point for retargeting; withheld spans in minor recordings "
          "should still be treated as gaps.",
          f"- {link('sensor-alignment-warnings.csv', 'Sensor-alignment warnings')} ({len(no_timeline)}): poses "
          "filtered, but jaw encoders and fingertip forces could not be joined, so there is no `timeline.csv`.",
          "- All withheld: " + ", ".join(f"`{r['session']}`" for r in rows if r["quality_tier"] == "5-all-withheld")
          + ". All five start between 08:24 and 08:27 UTC on November 22, on three devices. Several of the "
          "heaviest recordings below start in the same window, which points to a tracking outage rather than "
          "the filter.",
          "- Failed: " + "; ".join(f"`{r['session']}` ({r['error'].split(' in ')[0]}, chunk "
                                   f"{int(Path(r['error'].split(' in ')[-1]).stem) + 1} of {r['chunks']})"
                                   for r in rows if r["quality_tier"] == "6-failed")
          + ". The named chunk has no `/tracking/poses` messages even though its cameras and sensors recorded "
          "normally; the filter rejects the whole recording.",
          "- Other task candidates: " + ", ".join(f"`{r['session']}`" for r in rows
                                                  if r["task_hint"] == "other_task_candidate") + ".",
          "",
          "Recordings with the largest withheld share, excluding the all-withheld tier:",
          "",
          table(["Recording", "Task", "Withheld", "Duration (s)"],
                [[f"`{r['session']}`", r["task_hint"], f"{float(r['withheld_pct']):.1f}%",
                  f"{float(r['duration_s']):.0f}"] for r in worst]),
          "",
          "## Why samples were withheld",
          "",
          f"{link('review-events.csv', 'review-events.csv')} lists every decision with the hand, time range "
          "and absolute log timestamps for video lookup.",
          "",
          table(["Event", "Decision", "Count", "Seconds covered"],
                [[k, d, f"{n:,}", f"{kind_time[(k, d)]:,.1f}"] for (k, d), n in kinds.most_common()]),
          "",
          "Sudden position steps are the most frequent event but each covers one or two samples. Freezes "
          "followed by a jump, and long constant-position stretches, account for most withheld time. "
          "`sensor_alignment` time is the span of recordings whose sensor join failed; their poses are still filtered.",
          "",
          "## Files",
          "",
          table(["File", "Contents"],
                [[link("recordings.csv", "recordings.csv"), "One row per recording: `per-recording.csv` plus device, withheld %, quality tier and bottle shortlist flag"],
                 [link("per-recording.csv", "per-recording.csv"), "Unmodified output of `report_dataset.py`"],
                 [link("summary.json", "summary.json"), "Cohort totals"],
                 [link("verified-exports.csv", "verified-exports.csv"), "Output of `verify_filtered.py`"],
                 ["`report.html`", "Download and open locally for the generated cohort report"],
                 ["`by-quality/`, `by-task/`, `by-device/`", "The same rows split by category"],
                 ["`sessions/<device>/<recording>/`", "`audit.json` (every decision and evidence), `segments.csv` (kept and withheld runs per hand), `screen.json` (narration and task hint)"]]),
          "",
          "The complete per-sample exports (about 8 GB of `poses.csv` and `timeline.csv`) are on the "
          "original output drive. To regenerate them from the bucket, run [the cohort "
          "filter](../../work/bottle-quality/filter_cohort.py) as described in the [checkpoint "
          "instructions](../filtering-checkpoint/README.md#run-from-the-checkpoint). The [mounted-gripper "
          "demo](../UMI%20mounted%20demo/) includes its own compressed input timeline. The categorization "
          "command below builds these summary tables from finished exports.",
          "",
          "## Reproduce",
          "",
          "Follow *Run from the checkpoint* in the [checkpoint README](../filtering-checkpoint/README.md), then:",
          "",
          "```bash",
          ".venv/bin/python work/bottle-quality/categorize_cohort.py ~/umi-all-sessions outputs/full-cohort",
          "```",
          ""]
    (dest / "README.md").write_text("\n".join(md))
    print(f"{len(rows)} recordings, {len(events)} events, {len(ready)} bottle candidates on the quality shortlist")


if __name__ == "__main__":
    main()
