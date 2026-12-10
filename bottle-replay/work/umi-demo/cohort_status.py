"""Classify whole-recording retargetability from source, kinematic, motion and jaw-driver evidence."""
import argparse
import csv
import hashlib
import gzip
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bottle-quality"))
from retarget_inputs import read_timeline


def source_check(row, recordings, exports, screen):
    session = row["session"]
    if row["filter_status"] == "error":
        return "blocked", row.get("error") or "Input error", {}
    if row["filter_status"] != "filtered":
        return "untested", "Source filter pending", {}
    if row["timeline_exported"] != "True":
        return "blocked", "No joined timeline for both hands", {}
    if int(row["withheld_for_review"]):
        return "blocked", f"{row['withheld_for_review']} withheld hand positions in the full trajectory", {}

    for root in exports:
        folder = root / session
        for path in (folder / "timeline.csv", folder / "timeline.csv.gz", root / f"{session}.csv.gz"):
            if path.is_file():
                try:
                    timeline = read_timeline(path)
                except (ValueError, EOFError, gzip.BadGzipFile) as exc:
                    return "blocked", str(exc), {}
                expected = int(row["kept"]) + int(row["interpolated"])
                if len(timeline[0]) * 2 != expected or abs(timeline[0][-1] - float(row["duration_s"])) > 1e-5:
                    return "untested", "Local timeline coverage differs from the cohort entry", {}
                reference = screen.check(path, timeline) if screen is not None else {}
                return "passed", "Both wrists, timebase and four jaw encoders passed", reference
    audit_paths = [root / session / "audit.json" for root in exports]
    audit_paths.append(recordings.parent / "sessions" / session.split("_")[0] / session / "audit.json")
    for path in audit_paths:
        if path.is_file():
            saved = json.loads(path.read_text()).get("retarget_input")
            if saved and saved["status"] in {"passed", "blocked"}:
                return saved["status"], saved["reason"], {}
    return "untested", "Verify the pose timestamps, wrist orientations and jaw encoders on the exported timeline", {}


def index_runs(runs, driver_reports):
    by_id = {}
    audits = {}
    for path in driver_reports:
        audit = json.loads(path.read_text())
        key = audit["command_sha256"]
        if key in audits:
            raise ValueError("Select one driver audit per command file")
        audits[key] = audit
    matched = set()
    for run in runs:
        report = json.loads((run / "feasibility.json").read_text())
        purpose = report["purpose"]
        if purpose not in {"clearance_rehearsal", "bottle_contact"}:
            raise ValueError(f"Unknown simulation purpose {purpose}")
        entries = by_id.setdefault(report["source_recording"], {})
        if purpose in entries:
            raise ValueError("Select one placement per recording and purpose")
        driver = None
        commands = run / "sim-commands.csv"
        if commands.exists() and (audits or "command_sha256" in report):
            key = hashlib.sha256(commands.read_bytes()).hexdigest()
            if report.get("command_sha256", key) != key:
                raise ValueError(f"Commands differ from feasibility report in {run}")
            driver = audits.get(key)
            if driver is not None:
                if driver["waypoints"] != report["frames"]:
                    raise ValueError(f"Driver and replay waypoint counts differ in {run}")
                matched.add(key)
        entries[purpose] = report, driver
    if audits.keys() - matched:
        raise ValueError("A driver report does not match any selected replay's motor commands")
    return by_id


def motion_status(entry):
    if not entry:
        return "robot feasibility untested"
    report, _ = entry
    if "entire_path_passes_sim_screen" not in report:
        return "IK only"
    return "passes simulated motion checks" if report["entire_path_passes_sim_screen"] else "simulation flags for review"


def summarize(recordings, runs, exports=(), screen=None, driver_reports=()):
    by_id = index_runs(runs, driver_reports)
    with recordings.open() as f:
        rows = list(csv.DictReader(f))
    unknown = by_id.keys() - {r["session"] for r in rows}
    if unknown:
        raise ValueError("Run is outside the cohort: " + str(unknown))

    for row in rows:
        session = row["session"]
        status, reason, reference = source_check(row, recordings, exports, screen)
        standard = dict(reference_clip_start_s="", reference_clip_end_s="", reference_usable_waypoints="", reference_longest_usable_waypoints="", reference_ik="untested", reference_waypoints="", reference_ik_failures="",
                        reference_range_failures="", first_reference_failure_s="", reference_fixture_sha256="")
        standard.update(reference)
        runs_for_session = by_id.get(session, {})
        contact = runs_for_session.get("bottle_contact")
        clearance = runs_for_session.get("clearance_rehearsal")
        report, driver = contact or ({}, None)
        task_ik = "untested"
        motion = motion_status(contact)
        if report:
            task_ik = "needs_revision" if (report["ik_outside_tolerance_frames"] or report["out_of_range_control_frames"]) else "passed"
        jaw = "untested"
        if driver is not None:
            jaw = "needs_revision" if driver["waypoints_limited"] or driver["intervals_over_finger_speed"] else "passed"
        verdict = "source_passed_robot_untested"
        if status != "passed":
            verdict = "source_" + status
        elif contact:
            if (task_ik == "needs_revision" or motion == "simulation flags for review" or jaw == "needs_revision"
                    or report["speed_limit_exceeded_frames"] or report["arm_acceleration_exceeded_frames"]):
                verdict = "revise_tested_task_mapping"
            elif motion == "IK only":
                verdict = "task_ik_passed_motion_untested"
            elif jaw == "untested":
                verdict = "task_motion_passed_driver_untested"
            else:
                verdict = "passed_tested_simulation_and_driver_limits"
        elif standard["reference_ik"] != "untested":
            verdict = ("reference_ik_passed_task_untested" if standard["reference_ik"] == "passed"
                       else "revise_reference_placement")
        yield dict(session=session, retargeting_status=verdict, full_path_input=status, input_reason=reason,
                   **standard, task_ik_and_range=task_ik, task_waypoints=report.get("frames",""),
                   task_source_duration_s=report.get("source_duration_s",""), task_motion_flagged_waypoints=(
                       report["frames"] - report["frames_passing_motion_screen"] if "frames_passing_motion_screen" in report else ""),
                   task_driver_limits=jaw, driver_position_limited_waypoints=driver["waypoints_limited"] if driver else "",
                   driver_speed_limited_intervals=driver["intervals_over_finger_speed"] if driver else "",
                   source_filter=row["filter_status"], source_quality=row["quality_tier"], task_hint=row["task_hint"],
                   pose_samples_kept=row["kept"], pose_samples_interpolated=row["interpolated"],
                   pose_samples_withheld=row["withheld_for_review"], joined_sensor_timeline=row["timeline_exported"],
                   bottle_contact_motion_screen=motion, clearance_motion_screen=motion_status(clearance), hardware_replay="untested")


def write_status(recordings, out, runs=(), exports=(), screen=None, driver_reports=()):
    rows = list(summarize(recordings, runs, exports, screen, driver_reports))
    if not rows:
        raise ValueError("Empty recording inventory")
    with NamedTemporaryFile("w", newline="", dir=out.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(out)


def add_screen_options(p):
    p.add_argument("--run", type=Path, action="append", default=[], help="Saved task or clearance run")
    p.add_argument("--driver-report", type=Path, action="append", default=[], help="Driver audit for matching command file")
    p.add_argument("--exports", type=Path, action="append", default=[], help="Directory of per-session timeline exports")
    p.add_argument("--hunter-dir", type=Path, help="Hunter's extracted MuJoCo meshes and XMLs; enables reference IK")
    p.add_argument("--reference-fixture", type=Path, default=HERE.parents[1] / "outputs/UMI mounted demo/fixture.json")


def configured_screen(args):
    if args.hunter_dir is None:
        return None
    from kinematic_screen import KinematicScreen
    return KinematicScreen(args.hunter_dir, args.reference_fixture)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    add_screen_options(p)
    args = p.parse_args()
    write_status(args.recordings, args.out, args.run, args.exports, configured_screen(args), args.driver_report)
