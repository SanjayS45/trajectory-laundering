"""Calibrate once, solve the full recording, then play the fixed joint commands in MuJoCo."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from scipy.ndimage import maximum_filter1d, gaussian_filter1d

from model import build
from cap import ThreadRelease
from retarget import load_targets, solve_plan
from table_tag import register, rigid

DEMO = Path(__file__).resolve().parents[2] / "outputs/UMI mounted demo"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sim_register(m, fixture, out):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = m.camera("policy_rgb").id
    w, h = 960, 640
    with mujoco.Renderer(m, height=h, width=w) as renderer:
        renderer.update_scene(d, camera=cam)
        frame = renderer.render().copy()
    base_cam = np.eye(4)
    base_cam[:3, :3] = d.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    base_cam[:3, 3] = d.cam_xpos[cam]
    focal = h / 2 / np.tan(np.deg2rad(m.cam_fovy[cam]) / 2)
    cfg = {k: fixture[k] for k in ("id", "dictionary", "black_square_m")}
    cfg.update(
        image_size_px=[w, h],
        K=[[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0, 0, 1]],
        distortion=[0.0] * 5,
        T_base_camera_optical=base_cam.tolist(),
        source="simulation",
    )
    write_json(out / "sim-camera.json", cfg)
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out / "head-camera.png"), bgr)
    result = register(bgr, cfg)
    tag = rigid(result["T_base_tag"])
    truth = m.body("table_tag").id
    result["source"] = "simulated_head_camera"
    result["translation_error_mm"] = float(
        1000 * np.linalg.norm(tag[:3, 3] - d.xpos[truth])
    )
    result["angle_error_deg"] = float(
        np.rad2deg(
            Rotation.from_matrix(
                tag[:3, :3].T @ d.xmat[truth].reshape(3, 3)
            ).magnitude()
        )
    )
    return result


def place_lab_scene(m, fixture, tag):
    # Move the entire table fixture as one unit with respect to the stationary base.
    nominal = np.eye(4)
    nominal[:3, :3] = Rotation.from_euler("z", fixture["sim_tag_yaw_rad"]).as_matrix()
    nominal[:3, 3] = fixture["sim_tag_xyz_m"]
    transform_fixture(m, fixture, tag @ np.linalg.inv(nominal))


def shift_support_height(m, fixture, millimetres):
    if not np.isfinite(millimetres):
        raise ValueError("Fixture height offset must be finite")
    if millimetres:
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        normal = d.geom_xmat[m.geom("entity_table_top").id].reshape(3, 3)[:, 2]
        change = np.eye(4)
        change[:3, 3] = normal * (millimetres / 1000)
        transform_fixture(m, fixture, change)


def transform_fixture(m, fixture, change):
    rotation = Rotation.from_matrix(change[:3, :3])
    for name in ("entity_table_body", "table_tag"):
        i = m.body(name).id
        m.body_pos[i] = rotation.apply(m.body_pos[i]) + change[:3, 3]
        m.body_quat[i] = (
            rotation * Rotation.from_quat(m.body_quat[i], scalar_first=True)
        ).as_quat(scalar_first=True)
    free_joints = ["entity_aquafina_bottle_pose"]
    if "cap_thread" in fixture:
        free_joints.append("cap_free_pose")
    for name in free_joints:
        q = int(m.jnt_qposadr[m.joint(name).id])
        m.qpos0[q : q + 3] = rotation.apply(m.qpos0[q : q + 3]) + change[:3, 3]
        m.qpos0[q + 3 : q + 7] = (
            rotation * Rotation.from_quat(m.qpos0[q + 3 : q + 7], scalar_first=True)
        ).as_quat(scalar_first=True)
    mujoco.mj_setConst(m, mujoco.MjData(m))


def contact_categories(m):
    labels = []
    for i in range(m.ngeom):
        body = m.body(int(m.geom_bodyid[i])).name
        geom = m.geom(i).name or ""
        if "entity_table" in body:
            cat = "table"
        elif "aquafina_cap" in body:
            cat = "cap"
        elif "aquafina_bottle" in body:
            cat = "bottle"
        elif "_umi_" in body:
            cat = body.split("_umi_")[0] + " tool"
        elif "SLDASM2" in body:
            cat = "right arm"
        elif "SLDASM" in body:
            cat = "left arm"
        elif geom == "ground":
            cat = "ground"
        else:
            cat = "base"
        labels.append(cat)
    return labels


def simulate(m, arms, ts, xyz, ori, controls, out, cap_thread=None):
    d = mujoco.MjData(m)
    ids = [a for arm in arms for a in arm.act] + [a for arm in arms for a in arm.jaws]
    for arm_index, arm in enumerate(arms):
        d.qpos[arm.q] = controls[0, arm_index * 7 : arm_index * 7 + 7]
    # Feed forward arm gravity computed from the reference pose; saturated PD acts at each joint.
    kin = mujoco.MjData(m)
    av = np.concatenate([arm.v for arm in arms])
    aq = np.concatenate([arm.q for arm in arms])
    ff = np.zeros((len(ts), 14))
    for i in range(len(ts)):
        kin.qpos[aq] = controls[i, :14]
        mujoco.mj_forward(m, kin)
        ff[i] = kin.qfrc_bias[av]
    m.actuator_biasprm[ids[:14], 0] = ff[0]
    d.ctrl[ids] = controls[0]
    mujoco.mj_forward(m, d)
    mujoco.mj_step(m, d, nstep=int(round(0.4 / m.opt.timestep)))
    start = d.time
    nq = np.empty((len(ts), m.nq))
    errs = np.empty((len(ts), 2, 2))
    moving = np.empty_like(xyz)
    actual_joints = np.empty_like(controls)
    actual_rates = np.empty_like(controls)
    actuated = m.actuator_trnid[ids, 0]
    jaw_errors = np.empty((len(ts), 4))
    bottle = m.body("entity_aquafina_bottle").id
    cap = m.joint("entity_aquafina_cap_yaw").id
    cap_q = m.jnt_qposadr[cap]
    release = ThreadRelease(m, cap_thread) if cap_thread is not None else None
    cap_body = m.body("entity_aquafina_cap").id
    neck_offset = m.body_pos[
        m.body("cap_thread_guide").id if release else cap_body
    ].copy()
    released_yaw = None
    release_time = None
    obj = np.empty((len(ts), 7))
    bottle_start = m.qpos0[m.jnt_qposadr[m.joint("entity_aquafina_bottle_pose").id] :][
        :3
    ].copy()
    labels = contact_categories(m)
    # Save every geometry pair with penetrating contact at any 0.5-ms physics step.
    # Convert to readable categories only once per waypoint.
    pair_names = {}

    def describe(pair):
        if pair not in pair_names:
            g1, g2 = divmod(pair, m.ngeom)
            both = sorted((labels[g1], labels[g2]))
            names = {" / ".join(both)}
            for gid, other in ((g1, g2), (g2, g1)):
                geom = m.geom(gid).name or ""
                if geom.endswith(("_l_pad", "_r_pad")) and labels[other] in {
                    "bottle",
                    "cap",
                }:
                    names.add(geom + " on " + labels[other])
            pair_names[pair] = names
        return pair_names[pair]

    def collect(touched):
        if d.ncon:
            c = d.contact
            active = c.geom[c.dist <= 0]
            touched.update((active[:, 0] * m.ngeom + active[:, 1]).tolist())

    groups = []
    for k, t in enumerate(ts):
        touched = set()
        if k:
            steps = round((start + t - d.time) / m.opt.timestep)
            if steps <= 0:
                raise ValueError("Waypoint times must advance")
            # Update the feedforward position targets at intervals of at most 10 ms.
            nramps = max(1, int(np.ceil(steps * m.opt.timestep / 0.01)))
            for j, n in enumerate(
                np.diff(np.round(np.linspace(0, steps, nramps + 1)).astype(int))
            ):
                if n:
                    m.actuator_biasprm[ids[:14], 0] = (
                        ff[k - 1] + (ff[k] - ff[k - 1]) * (j + 1) / nramps
                    )
                    d.ctrl[ids] = (
                        controls[k - 1]
                        + (controls[k] - controls[k - 1]) * (j + 1) / nramps
                    )
                    for _ in range(int(n)):
                        mujoco.mj_step(m, d)
                        if release and release.update(d):
                            released_yaw = float(d.qpos[cap_q])
                            release_time = float(d.time - start)
                        collect(touched)
        if (
            abs(d.time - (start + t)) > m.opt.timestep
            or np.any(d.warning.number)
            or not np.isfinite(d.qpos).all()
        ):
            raise RuntimeError(
                f"Physics warning or reset at {t:.3f}s: {d.warning.number}"
            )
        mujoco.mj_forward(m, d)
        nq[k] = d.qpos
        actual_joints[k] = d.qpos[m.jnt_qposadr[actuated]]
        actual_rates[k] = d.qvel[m.jnt_dofadr[actuated]]
        jaw_errors[k] = actual_joints[k, 14:] - controls[k, 14:]
        for j, arm in enumerate(arms):
            errs[k, j, 0] = np.linalg.norm(d.site_xpos[arm.site] - xyz[k, j])
            R = Rotation.from_matrix(d.site_xmat[arm.site].reshape(3, 3))
            errs[k, j, 1] = (R.inv() * Rotation.from_quat(ori[k, j])).magnitude()
            moving[k, j] = d.site_xpos[arm.moving_site]
        obj[k, :3] = d.xpos[bottle] - bottle_start
        obj[k, 3] = np.rad2deg(np.arccos(np.clip(d.xmat[bottle, 8], -1, 1)))
        obj[k, 4] = d.qpos[cap_q] if released_yaw is None else released_yaw
        obj[k, 5] = released_yaw is not None
        seat = d.xpos[bottle] + d.xmat[bottle].reshape(3, 3) @ neck_offset
        obj[k, 6] = np.linalg.norm(d.xpos[cap_body] - seat)
        collect(touched)
        groups.append(set().union(*(describe(pair) for pair in touched)))
    np.savez_compressed(
        out / "sim-states.npz",
        time=ts,
        qpos=nq,
        moving_pad_center_m=moving,
        cap_released=obj[:, 5].astype(bool),
    )
    return errs, obj, groups, actual_joints, actual_rates, jaw_errors, release_time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--hunter-dir",
        required=True,
        type=Path,
        help="Hunter's mujoco folder containing both XMLs and meshes/",
    )
    p.add_argument("--fixture", type=Path, default=DEMO / "fixture.json")
    p.add_argument(
        "--timeline", type=Path, default=DEMO / "UMI006_20261121T191133Z.csv.gz"
    )
    p.add_argument(
        "--registration",
        type=Path,
        help="Camera-derived external registration for a lab-scene simulation",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument(
        "--fixture-height-offset-mm",
        type=float,
        default=0.0,
        help="Simulation sensitivity test. Shift the table and starting objects along the table normal after planning the hand trajectory.",
    )
    p.add_argument(
        "--cap-model", choices=("detachable", "hinged"), default="detachable"
    )
    p.add_argument(
        "--cap-turns",
        type=float,
        default=1.0,
        help="Positive loosening turns from the starting position until release (assumed)",
    )
    p.add_argument(
        "--cap-lead-mm",
        type=float,
        default=3.0,
        help="Axial travel per turn, in mm (assumed)",
    )
    p.add_argument(
        "--clearance-rehearsal",
        action="store_true",
        help="Park the bottle away from the hands and play the full wrist and jaw path at half speed",
    )
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "feasibility.json").exists():
        raise FileExistsError(
            "Choose a fresh output directory so results from different runs cannot be mixed"
        )
    fixture = json.loads(args.fixture.read_text())
    if args.cap_model == "detachable":
        fixture["cap_thread"] = dict(
            bottle_geometry="separate_neck",
            turns_to_release=args.cap_turns,
            lead_m_per_turn=args.cap_lead_mm / 1000,
        )
    else:
        fixture.pop("cap_thread", None)
    if args.clearance_rehearsal:
        fixture["bottle_placement_adjustment_m"] = [0.30, -0.18, 0.0]
    write_json(out / "run-fixture.json", fixture)
    if args.timeline.name.split(".csv")[0] != fixture[
        "recording"
    ] and args.timeline.name not in {"timeline.csv", "timeline.csv.gz"}:
        raise ValueError("Select the matching recording fixture")
    with tempfile.TemporaryDirectory() as tmp:
        m = build(args.hunter_dir, fixture, Path(tmp) / "plant.xml")
    if args.registration:
        reg = json.loads(args.registration.read_text())
        if any(reg[k] != fixture[k] for k in ("id", "dictionary", "black_square_m")):
            raise ValueError("Fixture marker and registration differ")
        place_lab_scene(m, fixture, rigid(reg["T_base_tag"]))
    else:
        reg = sim_register(m, fixture, out)
    reg["clearance_rehearsal"] = args.clearance_rehearsal
    reg["fixture_height_offset_mm"] = args.fixture_height_offset_mm
    reg["scene_placement"] = (
        "external_registration" if args.registration else "simulated_fixture"
    )
    write_json(out / "registration.json", reg)
    times, xyz, rot, jaw, missing = load_targets(
        args.timeline, fixture, rigid(reg["T_base_tag"]), 25
    )
    arms, cmd, ik = solve_plan(m, times, xyz, rot)
    controls = np.column_stack([cmd, jaw])
    ids = [a for arm in arms for a in arm.act] + [a for arm in arms for a in arm.jaws]
    lower, upper = m.actuator_ctrlrange[ids].T
    oob = ((controls < lower - 1e-8) | (controls > upper + 1e-8)).any(axis=1)
    rates = abs(np.diff(controls, axis=0)) / np.diff(times)[:, None]
    ik_good = (ik[:, :, 0].max(axis=1) <= 0.01) & (
        ik[:, :, 1].max(axis=1) <= np.deg2rad(8)
    )
    # These are candidate screening limits. A lab controller can impose tighter bounds.
    profile = (
        DEMO.parents[1]
        / "work/hexfellow-deploy-106/robot_resources/config/control/motion_profiles/x7-gp80-general-trajectory-sim-v2.yaml"
    )
    profile = yaml.safe_load(profile.read_text())
    speed_limits = np.r_[
        np.asarray(profile["arm_limits"]["velocity_rad_s"])
        * profile["reference_velocity_fraction"],
        np.full(4, 7.9),
    ]
    original_times = times.copy()
    accel_limits = np.array(profile["arm_limits"]["acceleration_rad_s2"])
    original_rates = rates.copy()

    def accelerations(q, t):
        dt = np.diff(t)
        slope = np.diff(q, axis=0) / dt[:, None]
        # Include the transition from a stationary boundary pose and back to rest.
        return np.row_stack(
            [
                2 * slope[0] / dt[0],
                np.diff(slope, axis=0) / ((dt[:-1] + dt[1:]) / 2)[:, None],
                -2 * slope[-1] / dt[-1],
            ]
        )

    original_acc = accelerations(cmd, times)
    # Stretch only time. Both hands, four hinges and orientations stay synchronized.
    dt = np.diff(times)
    stretch = np.ones_like(dt)
    for _ in range(12):
        velocity_ratio = (
            abs(np.diff(controls, axis=0)) / ((dt * stretch)[:, None] * speed_limits)
        ).max(axis=1)
        times = np.r_[0, np.cumsum(dt * stretch)]
        ar = np.sqrt((abs(accelerations(cmd, times)) / accel_limits).max(axis=1))
        required = np.maximum(velocity_ratio, np.maximum(ar[:-1], ar[1:]))
        if required.max() <= 1.000001:
            break
        above = np.where(required > 1, required * 1.025, 1)
        neighborhood = maximum_filter1d(above, 15)
        stretch *= np.maximum(above, gaussian_filter1d(neighborhood, 3))
    times = np.r_[0, np.cumsum(dt * stretch)] * (2 if args.clearance_rehearsal else 1)
    rates = abs(np.diff(controls, axis=0)) / np.diff(times)[:, None]
    arm_acc = accelerations(cmd, times)
    accel_bad = (abs(arm_acc) > accel_limits).any(axis=1)
    speed_bad = np.r_[False, (rates > speed_limits).any(axis=1)]
    report = dict(
        source_recording=fixture["recording"],
        source_duration_s=float(original_times[-1] - original_times[0]),
        replay_duration_s=float(times[-1]),
        original_speed_exceeded_intervals=int(
            (original_rates > speed_limits).any(axis=1).sum()
        ),
        original_acceleration_exceeded_frames=int(
            (abs(original_acc) > accel_limits).any(axis=1).sum()
        ),
        frames=len(times),
        tag_source=reg["source"],
        purpose="clearance_rehearsal" if args.clearance_rehearsal else "bottle_contact",
        physics_step_s=float(m.opt.timestep),
        encoder_missing_rows=missing,
        ik_p95_mm=(np.percentile(ik[:, :, 0], 95, axis=0) * 1000).tolist(),
        ik_max_mm=(ik[:, :, 0].max(axis=0) * 1000).tolist(),
        ik_max_angle_deg=np.rad2deg(ik[:, :, 1].max(axis=0)).tolist(),
        ik_outside_tolerance_frames=int((~ik_good).sum()),
        out_of_range_control_frames=int(oob.sum()),
        speed_limit_exceeded_frames=int(speed_bad.sum()),
        arm_acceleration_exceeded_frames=int(accel_bad.sum()),
        max_required_arm_rad_s=rates[:, :14].max(axis=0).tolist(),
        max_required_gripper_rad_s=rates[:, 14:].max(axis=0).tolist(),
        physical_run="pending lab calibration and driver",
        thresholds={
            "position_mm": 10,
            "angle_deg": 8,
            "sim_speed_rad_s": speed_limits.tolist(),
        },
    )
    with (out / "sim-commands.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["replay_time_s", "recording_time_s"]
            + [m.actuator(j).name + "_rad" for j in ids]
        )
        w.writerows(np.round(np.column_stack([times, original_times, controls]), 8))
    report["command_sha256"] = hashlib.sha256((out / "sim-commands.csv").read_bytes()).hexdigest()
    write_json(out / "feasibility.json", report)
    print(json.dumps(report), flush=True)
    if args.plan_only:
        return
    shift_support_height(m, fixture, args.fixture_height_offset_mm)
    # Out-of-range inputs are kept in the trace. Never count the simulator's actuator clamp as success.
    errs, obj, groups, actual_joints, actual_rates, jaw_errors, release_time = simulate(
        m, arms, times, xyz, rot, controls, out, fixture.get("cap_thread")
    )
    contact_counts = {
        c: sum(c in g for g in groups) for c in sorted(set.union(*groups))
    }
    bad_contact_names = [
        c
        for c in contact_counts
        if (("table" in c or "ground" in c) and ("tool" in c or "arm" in c))
        or ("left" in c and "right" in c)
        or ("base" in c and ("arm" in c or "tool" in c))
        or ("arm" in c and ("tool" in c or c.split(" / ")[0] == c.split(" / ")[1]))
    ]
    bad_contact = np.array([any(c in g for c in bad_contact_names) for g in groups])
    dynamic_good = (errs[:, :, 0].max(axis=1) <= 0.01) & (
        errs[:, :, 1].max(axis=1) <= np.deg2rad(8)
    )
    eligible = ik_good & dynamic_good & ~speed_bad & ~accel_bad & ~oob & ~bad_contact
    joint_limits = m.jnt_range[m.actuator_trnid[ids, 0]]
    margin = np.maximum(
        joint_limits[:, 0] - actual_joints, actual_joints - joint_limits[:, 1]
    )
    dynamic_joint_bad = (margin > np.deg2rad(0.5)).any(axis=1)
    dynamic_speed_bad = (abs(actual_rates) > speed_limits).any(axis=1)
    eligible &= ~dynamic_joint_bad & ~dynamic_speed_bad
    with (out / "frame-review.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "replay_time_s",
                "recording_time_s",
                "left_ik_mm",
                "right_ik_mm",
                "left_ik_deg",
                "right_ik_deg",
                "left_dynamic_mm",
                "right_dynamic_mm",
                "left_dynamic_deg",
                "right_dynamic_deg",
                "ctrl_range_exceeded",
                "speed_exceeded",
                "arm_acceleration_exceeded",
                "contact_review",
                "contacts_since_prior_waypoint",
                "bottle_tilt_deg",
                "cap_yaw_rad",
                "actual_joint_range_over_0_5_deg",
                "actual_joint_speed_exceeded",
                "max_jaw_following_error_deg",
                "bottle_on_side_over_75_deg",
                "within_motion_screen",
                "cap_released",
                "cap_center_from_seat_mm",
            ]
        )
        for k, t in enumerate(times):
            w.writerow(
                [
                    round(t, 5),
                    round(original_times[k], 5),
                    *np.round(ik[k, :, 0] * 1000, 3),
                    *np.round(np.rad2deg(ik[k, :, 1]), 3),
                    *np.round(errs[k, :, 0] * 1000, 3),
                    *np.round(np.rad2deg(errs[k, :, 1]), 3),
                    int(oob[k]),
                    int(speed_bad[k]),
                    int(accel_bad[k]),
                    int(bad_contact[k]),
                    " | ".join(sorted(groups[k])),
                    round(obj[k, 3], 3),
                    round(obj[k, 4], 4),
                    int(dynamic_joint_bad[k]),
                    int(dynamic_speed_bad[k]),
                    round(float(np.rad2deg(abs(jaw_errors[k]).max())), 3),
                    int(obj[k, 3] > 75),
                    int(eligible[k]),
                    int(obj[k, 5]),
                    round(1000 * obj[k, 6], 3),
                ]
            )
    report.update(
        dynamic_p95_mm=(1000 * np.percentile(errs[:, :, 0], 95, axis=0)).tolist(),
        dynamic_max_mm=(1000 * errs[:, :, 0].max(axis=0)).tolist(),
        dynamic_outside_tolerance_frames=int((~dynamic_good).sum()),
        contact_sample_counts=contact_counts,
        collision_review_frames=int(bad_contact.sum()),
        frames_passing_motion_screen=int(eligible.sum()),
        actual_joint_range_exceeded_frames=int(dynamic_joint_bad.sum()),
        actual_joint_speed_exceeded_frames=int(dynamic_speed_bad.sum()),
        max_jaw_following_error_deg=np.rad2deg(abs(jaw_errors).max(axis=0)).tolist(),
        actual_joint_state_sample_note="At replay waypoints; contact pairs checked every physics step.",
        gripper_jaw_force_commanded=False,
        max_bottle_tilt_deg=float(obj[:, 3].max()),
        final_bottle_displacement_m=obj[-1, :3].tolist(),
        cap_yaw_change_deg=float(np.rad2deg(obj[-1, 4] - obj[0, 4])),
        first_tip_over_45_recording_s=(
            float(original_times[np.flatnonzero(obj[:, 3] > 45)[0]])
            if np.any(obj[:, 3] > 45)
            else None
        ),
        final_bottle_tilt_deg=float(obj[-1, 3]),
        peak_bottle_lift_mm=float(obj[:, 2].max() * 1000),
        contact_check_interval_s=float(m.opt.timestep),
        numeric_warnings=0,
        entire_path_passes_sim_screen=bool(eligible.all()),
        fixture_height_offset_mm=args.fixture_height_offset_mm,
        cap_model=args.cap_model,
        cap_thread=fixture.get("cap_thread"),
        cap_release_recording_s=(
            float(np.interp(release_time, times, original_times))
            if release_time is not None
            else None
        ),
        cap_max_loosening_turns=float(obj[:, 4].max() / (2 * np.pi)),
        cap_max_distance_from_seat_mm=float(1000 * obj[:, 6].max()),
        cad_grasp_success="unverified; contact and cap release alone do not establish a successful task",
    )
    write_json(out / "feasibility.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
