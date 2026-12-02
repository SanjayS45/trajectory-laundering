"""Recover verified local windows when a complete session has a missing stream or an empty chunk."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

from filter_recordings import process
from probe_clips import (
    ROOT,
    Store,
    extract,
    paired_intervals,
    published_spans,
    recordings,
)


def recover_tracking(name, objects, store, out):
    device, session = name.split("_")
    chunks, positions = [], []
    origin = None
    for obj in objects:
        with TemporaryDirectory(dir=out) as tmp:
            tmp = Path(tmp)
            raw = store.fetch(obj, tmp / "data.mcap")
            entry = dict(
                object=obj["name"], generation=obj["generation"], crc32c=obj["crc32c"]
            )
            try:
                audit = process(
                    [raw], device, session, tmp, Path(__file__).with_name("evidence")
                )
            except ValueError as exc:
                if not str(exc).startswith("No tracking poses in "):
                    raise
                entry["outcome"] = "missing_tracking"
            else:
                stamp = audit["time_origin_ns"]
                if origin is None:
                    origin = stamp
                offset = (stamp - origin) / 1e9
                with (tmp / "segments.csv").open() as f:
                    segs = list(csv.DictReader(f))
                for row in segs:
                    if row["filter_action"] == "interpolated":
                        row["filter_action"] = "withheld_for_review"
                positions.extend(
                    (s + offset, e + offset, n)
                    for s, e, n in paired_intervals(segs, audit["paired_timestamps"])
                )
                entry.update(
                    outcome="positions_filtered",
                    first_pose_ns=stamp,
                    last_pose_ns=stamp + round(audit["duration_s"] * 1e9),
                    hand_samples=audit["hand_samples"],
                    joined_within_chunk=audit["timeline_exported"],
                )
            chunks.append(entry)
    return origin, positions, chunks


def recover(row, objects, store, out):
    name = row["session"]
    audit_path = out / (name + ".json")
    if audit_path.is_file():
        return json.loads(audit_path.read_text())["window_outcome"]
    if row["clip_source_status"] == "source_error":
        origin, spans, chunks = recover_tracking(name, objects, store, out)
    else:
        origin, spans = published_spans(name, objects, store)
        chunks = []
    report = dict(
        session=name,
        original_status=row["clip_source_status"],
        recording_origin_ns=origin,
        chunks=chunks,
        accepted_intervals=spans,
        window_outcome="no_paired_source",
    )
    if spans:
        try:
            extract(
                name,
                objects,
                store,
                out,
                alternate=True,
                source=(origin, spans),
                max_attempts=12,
            )
        except ValueError as exc:
            if str(exc) != "No sampled window fully covered by one pinned MCAP object":
                raise
            report["window_outcome"] = "no_joined_window_in_attempts"
        else:
            report["window_outcome"] = "joined_window"
            report["source"] = json.loads((out / name / "source.json").read_text())
    tmp = audit_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(audit_path)
    return report["window_outcome"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gcloud", default="gcloud")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--audit-output", type=Path, help="Write the combined source recovery audit"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    store = Store(args.gcloud, "gradient-umi-gripper-data", None)
    groups = recordings(ROOT / "outputs/filtering-checkpoint/mcap-inventory.json")
    with (ROOT / "outputs/full-cohort/clip-screen.csv").open() as f:
        cases = [
            r
            for r in csv.DictReader(f)
            if r["clip_source_status"] in {"missing_sensor_join", "source_error"}
        ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(recover, r, groups[r["session"]], store, args.out): r["session"]
            for r in cases
        }
        for job in as_completed(jobs):
            print(jobs[job], job.result(), flush=True)
    if args.audit_output:
        audits = [
            json.loads((args.out / (r["session"] + ".json")).read_text()) for r in cases
        ]
        stage = args.audit_output.with_suffix(".tmp")
        stage.write_text(json.dumps(audits, indent=2) + "\n")
        stage.replace(args.audit_output)
