"""Reconcile published source decisions, clip witnesses and exclusions for a completed cohort."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def by_session(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    data = {r["session"]: r for r in rows}
    if len(rows) != len(data):
        raise ValueError(f"Duplicate session in {path}")
    return data


def verify(cohort, inventory):
    recordings = by_session(cohort / "recordings.csv")
    source = by_session(cohort / "clip-screen.csv")
    whole = by_session(cohort / "retargeting.csv")
    decisions = by_session(cohort / "clip-retargeting.csv")
    if not recordings.keys() == source.keys() == whole.keys() == decisions.keys():
        raise ValueError("Recording inventories disagree")
    objects = json.loads(inventory.read_text())
    by_recording = defaultdict(list)
    for obj in objects:
        _, device, session, *_ = obj["name"].split("/")
        by_recording[device + "_" + session].append(obj)
    if by_recording.keys() != recordings.keys():
        raise ValueError("Cohort differs from the pinned MCAP inventory")
    windows = defaultdict(list)
    with (cohort / "candidate-intervals.csv").open() as inp:
        for row in csv.DictReader(inp):
            if int(row["paired_samples"]) < 2 or float(row["end_s"]) <= float(
                row["start_s"]
            ):
                raise ValueError(f"Invalid candidate window {row}")
            windows[row["session"]].append((float(row["start_s"]), float(row["end_s"])))
    if windows.keys() - recordings.keys():
        raise ValueError("Unexpected recording in interval list")
    recovery = {
        r["session"]: r
        for r in json.loads((cohort / "input-recovery.json").read_text())
    }
    missing_full_export = {
        n
        for n, r in source.items()
        if r["clip_source_status"] in {"missing_sensor_join", "source_error"}
    }
    if recovery.keys() != missing_full_export:
        raise ValueError("Missing export recovery audits")
    pinned = {o["name"]: o["generation"] for o in objects}
    for name, audit in recovery.items():
        if audit["original_status"] == "source_error":
            chunks = audit["chunks"]
            if {c["object"] for c in chunks} != {
                o["name"] for o in by_recording[name]
            } or any(pinned[c["object"]] != c["generation"] for c in chunks):
                raise ValueError(f"Recovery skipped a source file: {name}")
        if audit["window_outcome"] == "joined_window":
            origin = audit["source"]
            if pinned.get(origin["object"]) != origin["generation"] or not any(
                a <= origin["start_s"] <= origin["end_s"] <= b
                for a, b, _ in audit["accepted_intervals"]
            ):
                raise ValueError(
                    f"Recovered window has no pinned source interval: {name}"
                )
            if decisions[name]["evidence"] != "recovered_source_window":
                raise ValueError(f"Recovered input lacks IK screening: {name}")
    totals = Counter()
    for name, row in recordings.items():
        src, full, decision = source[name], whole[name], decisions[name]
        if row["filter_status"] == "filtered":
            folder = cohort / "sessions" / row["device"] / name
            audit = json.loads((folder / "audit.json").read_text())
            if audit["session"] != name:
                raise ValueError(f"Wrong audit for {name}")
            screen = json.loads((folder / "screen.json").read_text())
            expected = sorted(by_recording[name], key=lambda obj: obj["name"])
            if [
                p.removeprefix("gs://gradient-umi-gripper-data/")
                for p in audit["source_files"]
            ] != [obj["name"] for obj in expected] or screen["source_generations"] != [
                obj["generation"] for obj in expected
            ]:
                raise ValueError(f"Source file or generation mismatch in {name}")
            counts = Counter()
            with (folder / "segments.csv").open() as f:
                for seg in csv.DictReader(f):
                    counts[seg["filter_action"]] += int(seg["samples"])
            for action, key in (
                ("kept", "observed"),
                ("interpolated", "estimated"),
                ("withheld_for_review", "review"),
            ):
                if (
                    counts[action] != int(row[action])
                    or counts[action] != audit["hand_samples"][key]
                ):
                    raise ValueError(
                        f"Source decisions disagree in {name} for {action}"
                    )
            totals.update(counts)
        if full["full_path_input"] == "untested" or (
            full["full_path_input"] == "passed" and full["reference_ik"] == "untested"
        ):
            raise ValueError(f"Full-path check pending: {name}")
        if (
            src["clip_source_status"] == "partial_position_candidate"
            and decision["evidence"] != "independently_anchored_window"
        ):
            raise ValueError(f"Partial recording lacks a probe: {name}")
        if decision["decision"] == "has_kinematic_clip":
            lo, hi = float(decision["start_s"]), float(decision["end_s"])
            if name in recovery:
                recovered = recovery[name]["source"]
                accepted = [(recovered["start_s"], recovered["end_s"])]
            else:
                accepted = windows[name]
            if (
                int(decision["consecutive_waypoints"]) < 2
                or hi <= lo
                or not any(a - 1e-5 <= lo and hi <= b + 1e-5 for a, b in accepted)
            ):
                raise ValueError(
                    f"Passing clip outside accepted paired positions: {name}"
                )
        elif decision["decision"] not in {
            "review",
            "exclude_no_paired_motion",
            "exclude_current_export",
        }:
            raise ValueError(f"Unknown clip decision: {name}")
        elif decision["decision"] == "exclude_no_paired_motion" and (
            windows[name] or src["paired_intervals"] != "0"
        ):
            raise ValueError(f"Excluded a candidate recording: {name}")
        elif decision["decision"] == "exclude_current_export" and src[
            "clip_source_status"
        ] not in {"missing_sensor_join", "source_error"}:
            raise ValueError(f"Unjustified source exclusion: {name}")
        elif decision["decision"] == "review" and not decision["evidence"]:
            raise ValueError(f"No evidence behind review: {name}")
    passing = [
        float(r["passing_duration_s"])
        for r in decisions.values()
        if r["decision"] == "has_kinematic_clip"
    ]
    return dict(
        source_objects=len(objects),
        recordings=len(recordings),
        source_samples=dict(totals),
        source_decisions=dict(
            Counter(r["clip_source_status"] for r in source.values())
        ),
        clip_decisions=dict(Counter(r["decision"] for r in decisions.values())),
        recovered_windows=dict(Counter(r["window_outcome"] for r in recovery.values())),
        recordings_with_verified_span_at_least_half_second=sum(
            t >= 0.5 for t in passing
        ),
        recordings_with_verified_span_at_least_one_second=sum(
            t >= 1.0 for t in passing
        ),
        full_path_checks=dict(Counter(r["full_path_input"] for r in whole.values())),
        reference_ik=dict(Counter(r["reference_ik"] for r in whole.values())),
        candidate_intervals=sum(map(len, windows.values())),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", type=Path)
    p.add_argument("--inventory", type=Path)
    args = p.parse_args()
    inventory = (
        args.inventory
        or args.cohort.parent / "filtering-checkpoint/mcap-inventory.json"
    )
    print(json.dumps(verify(args.cohort, inventory), indent=2))
