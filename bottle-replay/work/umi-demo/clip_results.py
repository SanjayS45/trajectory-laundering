"""Record positive kinematic evidence and exclude only clips with definitive input failures."""

import argparse
import csv
import json
from pathlib import Path


def decisions(sources, full, probes):
    for src in sources:
        name = src["session"]
        run = full[name]
        kind = src["clip_source_status"]
        result = dict(
            session=name,
            decision="review",
            reason="",
            source_status=kind,
            full_path_status=run["retargeting_status"],
            evidence="",
            start_s="",
            end_s="",
            passing_duration_s="",
            consecutive_waypoints="",
            sampled_start_s="",
            sampled_end_s="",
            placements_tried="",
            placement_dx_m="",
            placement_dy_m="",
            placement_dz_m="",
            reference_fixture_sha256="",
            hardware_replay="untested",
        )
        if kind == "no_paired_motion" or (
            kind == "missing_sensor_join" and src.get("paired_intervals") == "0"
        ):
            result.update(
                decision="exclude_no_paired_motion",
                reason="No two consecutive accepted positions for both hands",
            )
        elif kind in {"source_error", "missing_sensor_join"} and not probes.get(name):
            result.update(decision="exclude_current_export", reason=src["reason"])
        elif (
            run["task_ik_and_range"] == "passed" and run["full_path_input"] == "passed"
        ):
            result.update(
                decision="has_kinematic_clip",
                reason="Full task trajectory passed IK and actuator ranges at the adjusted placement",
                evidence="task_specific_placement",
                start_s=0,
                end_s=run["task_source_duration_s"],
                consecutive_waypoints=run["task_waypoints"],
            )
        elif int(run.get("reference_longest_usable_waypoints") or 0) >= 2:
            result.update(
                decision="has_kinematic_clip",
                reason="Consecutive paired targets passed in the full reference run",
                evidence="whole_path_reference",
                start_s=run["reference_clip_start_s"],
                end_s=run["reference_clip_end_s"],
                consecutive_waypoints=run["reference_longest_usable_waypoints"],
                placement_dx_m=0,
                placement_dy_m=0,
                placement_dz_m=0,
                reference_fixture_sha256=run["reference_fixture_sha256"],
            )
        else:
            options = probes.get(name, [])
            if options:
                best = max(
                    options, key=lambda p: int(p.get("longest_passing_waypoints") or 0)
                )
                result.update(
                    decision="has_kinematic_clip"
                    if best["clip_test"] == "has_kinematic_clip"
                    else "review",
                    reason=best["reason"],
                    evidence="recovered_source_window"
                    if kind in {"source_error", "missing_sensor_join"}
                    else "independently_anchored_window",
                    sampled_start_s=best.get("source_start_s", ""),
                    sampled_end_s=best.get("source_end_s", ""),
                    placements_tried=best.get("attempts", ""),
                    start_s=best["passing_start_s"],
                    end_s=best["passing_end_s"],
                    consecutive_waypoints=best["longest_passing_waypoints"],
                    reference_fixture_sha256=best["reference_fixture_sha256"],
                )
                for key in ("placement_dx_m", "placement_dy_m", "placement_dz_m"):
                    result[key] = best[key]
            else:
                result["reason"] = (
                    "No passing pair documented; another window or placement may work"
                )
        if (
            result["decision"] == "has_kinematic_clip"
            and result["start_s"] != ""
            and result["end_s"] != ""
        ):
            result["passing_duration_s"] = round(
                float(result["end_s"]) - float(result["start_s"]), 6
            )
        yield result


def write_report(cohort, directories, output, probe_output=None):
    with (cohort / "clip-screen.csv").open() as f:
        sources = list(csv.DictReader(f))
    with (cohort / "retargeting.csv").open() as f:
        full = {r["session"]: r for r in csv.DictReader(f)}
    probes = {}
    window_rows = []
    for directory in directories:
        for path in directory.glob("UMI*/clip-ik.json"):
            obj = json.loads(path.read_text())
            if obj["session"] != path.parent.name or obj["session"] not in full:
                raise ValueError(f"Unexpected probe source {path}")
            probes.setdefault(obj["session"], []).append(obj)
            window_rows.append(obj)
    if probe_output and window_rows:
        windows_temp = probe_output.with_suffix(".tmp")
        with windows_temp.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(window_rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(
                sorted(window_rows, key=lambda r: (r["session"], r["source_start_s"]))
            )
        windows_temp.replace(probe_output)
    rows = list(decisions(sources, full, probes))
    if len(rows) != len(full) or len({r["session"] for r in rows}) != len(full):
        raise ValueError("Source and reference inventories differ")
    temp = output.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--probes", action="append", type=Path, default=[])
    p.add_argument(
        "--window-report",
        type=Path,
        help="Save each independently tested window and its outcome",
    )
    args = p.parse_args()
    write_report(args.cohort, args.probes, args.out, args.window_report)
