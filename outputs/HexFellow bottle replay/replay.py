"""Simulate a full filtered bimanual UMI recording in Zi's HexFellow deployment stack."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from hexfellow_deploy.actuation import deployment
from hexfellow_deploy.interfaces.contract import Action
from hexfellow_deploy.robot.joints import SIDES
from hexfellow_deploy.simulation import SimulationPlant
from hexfellow_deploy.workspace import activate, build_shared_executor

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REPO = PROJECT / "work" / "hexfellow-deploy-106"


def prepare_scene(config, scratch):
    template = REPO / "configs/scenes/apple_on_table.yaml"
    scene = yaml.safe_load(template.read_text())
    for settings, key in [
        (scene["robot"], "source_checkout"),
        (scene["robot"], "assembly"),
        (scene["camera"], "calibration"),
    ]:
        settings[key] = str((template.parent / settings[key]).resolve())
    table = next(entity for entity in scene["entities"] if entity["name"] == "table")
    scene["entities"] = [table]
    top = next(part for part in table["boxes"] if part["name"] == "top")
    nominal_top = top["position_m"][2] + top["size_m"][2] / 2
    table["position_m"] = [
        config["counter_near_edge_x_m"] + top["size_m"][0] / 2,
        0.0,
        config["counter_height_m"] - nominal_top,
    ]
    path = scratch / "countertop.yaml"
    path.write_text(yaml.safe_dump(scene))
    return path


def sensor_column(rows, side, field):
    return np.array([float(row[f"{side}_{field}"] or "nan") for row in rows])


class Demonstration:
    def __init__(self, path, config):
        with path.open() as f:
            rows = list(csv.DictReader(f))
        self.time = np.array([float(row["seconds_from_first_pose"]) for row in rows])
        if self.time[0] != 0 or np.any(np.diff(self.time) <= 0):
            raise ValueError(
                "The pose timeline must start at zero and increase strictly."
            )
        world_rotation = Rotation.from_euler("z", config["yaw_deg"], degrees=True)
        target_anchor = [
            *config["target_anchor_xy_m"],
            config["counter_height_m"] + config["anchor_height_above_counter_m"],
        ]
        self.positions, self.states, self.flags = {}, {}, {}
        for side in SIDES:
            pos = np.column_stack(
                [
                    sensor_column(rows, side, f"candidate_floor_{axis}_m")
                    for axis in "xyz"
                ]
            )
            track_rot = Rotation.from_quat(
                np.column_stack(
                    [sensor_column(rows, side, f"raw_floor_q{axis}") for axis in "xyzw"]
                )
            )
            pos += track_rot.apply(config["tracker_to_grasp_local_m"][side])
            valid = np.isfinite(pos).all(axis=1)
            if not valid.any():
                raise ValueError(f"No supported positions for {side}")
            flags = np.array(
                [row[f"{side}_position_status"] for row in rows], dtype=object
            )
            first = np.flatnonzero(valid)[0]
            # A missing opening uses a prepositioned hand. Interior gaps hold the last known target.
            pos[:first] = pos[first]
            for i in np.flatnonzero(~valid & (np.arange(len(pos)) > first)):
                pos[i] = pos[i - 1]
            flags[~valid] = "simulated_hold_unobserved"
            self.positions[side] = (
                world_rotation.apply(pos - config["source_anchor_floor_m"])
                + target_anchor
            )
            self.flags[side] = flags
            angles = sensor_column(rows, side, "jaw_left_encoder_deg") - sensor_column(
                rows, side, "jaw_right_encoder_deg"
            )
            aperture = (angles + 180) % 360 - 180
            thresholds = config["jaw_thresholds_deg"][side]
            if thresholds["close"] >= thresholds["open"]:
                raise ValueError("Close threshold must be below open threshold")
            state = 1
            states = []
            for value in aperture:
                if value <= thresholds["close"]:
                    state = 0
                elif value >= thresholds["open"]:
                    state = 1
                states.append(state)
            self.states[side] = np.array(states)

    def sample(self, t):
        i = int(
            np.clip(
                np.searchsorted(self.time, t, side="right") - 1, 0, len(self.time) - 1
            )
        )
        j = min(i + 1, len(self.time) - 1)
        weight = (
            0
            if i == j
            else np.clip((t - self.time[i]) / (self.time[j] - self.time[i]), 0, 1)
        )
        positions, flags = {}, {}
        for s in SIDES:
            blend = (
                0
                if "simulated_hold_unobserved" in (self.flags[s][i], self.flags[s][j])
                else weight
            )
            positions[s] = (1 - blend) * self.positions[s][i] + blend * self.positions[
                s
            ][j]
            flags[s] = self.flags[s][i]
            if blend > 0 and self.flags[s][j] == "estimated_review":
                flags[s] = "estimated_review"
        return positions, {s: int(self.states[s][i]) for s in SIDES}, flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timeline",
        type=Path,
        default=HERE.parent / "Bottle motion audit/bottle-full-timeline.csv",
    )
    parser.add_argument("--config", type=Path, default=HERE / "placement.json")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument(
        "--scratch", type=Path, default=PROJECT / "work/bottle-replay/run"
    )
    args = parser.parse_args()
    args.scratch.mkdir(exist_ok=True, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(args.config.read_text())
    demo = Demonstration(args.timeline, cfg)
    activate(REPO)
    _, _, profile, metadata = deployment(
        REPO, Path("configs/hardware/general_ik.yaml"), execute=False
    )
    plant = SimulationPlant(
        prepare_scene(cfg, args.scratch),
        args.scratch,
        effort_limits=metadata["effort_limits_nm"],
        profile=profile,
        realtime=False,
    )
    try:
        simulate(demo, plant, profile, metadata, args)
    finally:
        plant.close()


def simulate(demo, plant, profile, metadata, args):
    plant.acquire()
    dt = profile.control_dt_s
    executor = build_shared_executor(metadata, dt)
    executor.ik.control_clock = plant.clock
    executor.ik.initialize_reference(plant.read(), stationary_reference=True)
    # Encoder FK supplies the home pose in the base frame. Sim truth is only used for offline measurement.
    executor.kinematics.update(plant.read()["joint_positions"])
    home = {s: executor.kinematics.pose(s).translation.copy() for s in SIDES}
    orientation = {
        s: Rotation.from_matrix(executor.kinematics.pose(s).rotation).as_quat().tolist()
        for s in SIDES
    }
    start, _, _ = demo.sample(0)
    prep = 14.0
    above_edge = {
        s: np.array(
            [home[s][0] + 0.045, home[s][1], max(start[s][2], home[s][2]) + 0.035]
        )
        for s in SIDES
    }
    final = demo.time[-1]
    results, snapshots, sample_times = [], [], []
    statuses = Counter()
    measurements = {s: [] for s in SIDES}
    fieldnames = ["recording_s", "ik_status"]
    for s in SIDES:
        fieldnames += [
            f"{s}_{kind}_{axis}_m" for kind in ("target", "measured") for axis in "xyz"
        ]
        fieldnames += [
            f"{s}_error_mm",
            f"{s}_command_open",
            f"{s}_measured_gap_m",
            f"{s}_position_status",
        ]
    count = int(np.ceil((prep + final) / dt))
    for tick in range(count + 1):
        t = min(tick * dt - prep, final)
        pos, jaws, flags = demo.sample(max(0, t))
        if t < 0:
            elapsed = t + prep
            if elapsed < 6:
                begin, end, phase = home, above_edge, elapsed / 6
            else:
                begin, end, phase = above_edge, start, min(1.0, (elapsed - 6) / 6)
            fraction = phase**3 * (10 - 15 * phase + 6 * phase**2)
            pos = {s: begin[s] + fraction * (end[s] - begin[s]) for s in SIDES}
            jaws = {s: 1 for s in SIDES}
        action = {
            s: {
                "position_m": pos[s].tolist(),
                "quaternion_xyzw": orientation[s],
                "gripper_open": jaws[s],
            }
            for s in SIDES
        }
        measured = plant.read()
        executor.submit(Action.from_dict(action), measured)
        command, diagnostic = executor.tick(measured)
        sequence = tick + 1
        plant.submit(sequence, command, executor.ik.last_result.mit)
        plant.advance(dt)
        if plant.acknowledgement(sequence) is None:
            raise RuntimeError(f"Missed simulated command {sequence}")
        if t < 0:
            continue
        statuses[diagnostic["ik_status"]] += 1
        row = [t, diagnostic["ik_status"]]
        for s in SIDES:
            actual = plant.data.site(f"{s}_tcp").xpos.copy()
            error = float(np.linalg.norm(actual - pos[s]) * 1000)
            gap = sum(
                float(plant.data.joint(f"{s}_jaw_{name}").qpos[0])
                for name in ("positive", "negative")
            )
            row += [*pos[s], *actual, error, jaws[s], gap, flags[s]]
            measurements[s].append(error)
        results.append(row)
        sample_times.append(t)
        snapshots.append(plant.data.qpos.copy())
        if len(results) % 1000 == 0:
            print(
                f"{t:.1f} s finished; last position errors {[round(measurements[s][-1], 1) for s in SIDES]} mm",
                flush=True,
            )
    with (args.output / "tracking.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fieldnames)
        w.writerows(results)
    np.savez_compressed(
        args.scratch / "simulated_states.npz", time=sample_times, qpos=snapshots
    )
    summary = {
        "duration_s": float(final),
        "control_period_s": dt,
        "source_pose_count": len(demo.time),
        "recorded_control_samples": len(results),
        "setup_s": prep,
        "acknowledged_ticks_including_setup": count + 1,
        "ik_status_counts": dict(statuses),
        "position_error_mm": {},
        "jaw_transitions": {},
        "target_rotation_xyzw": orientation,
        "source": args.timeline.name,
    }
    for s in SIDES:
        e = np.asarray(measurements[s])
        summary["position_error_mm"][s] = dict(
            median=float(np.median(e)),
            p95=float(np.percentile(e, 95)),
            max=float(e.max()),
            max_at_s=sample_times[e.argmax()],
        )
        summary["jaw_transitions"][s] = int(np.count_nonzero(np.diff(demo.states[s])))
    (args.output / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
