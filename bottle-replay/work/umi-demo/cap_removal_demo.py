"""Run a scripted two-gripper cap removal in MuJoCo and render the resulting motion."""

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cap import ThreadRelease
from model import build
from replay import DEMO, shift_support_height, write_json
from retarget import solve_plan

WAYPOINT_SECONDS = 0.025


def jaw_commands(opening):
    grip = np.radians(45.6 - opening)
    return [-grip, grip]


def right_wrist_strokes():
    # Fixed top-down maneuver. Each row specifies tool height above the seated cap,
    # wrist yaw, right jaw opening and left jaw opening. Angles are in degrees.
    tip_offset = 0.026
    first_yaw = -165
    stroke = 103
    pose = np.array([tip_offset + 0.025, first_yaw, 30.0, 33.0])
    parameters, phases = [], []

    def move(label, duration, *, height=None, yaw=None, right=None, left=None):
        nonlocal pose
        target = np.array(
            [
                old if new is None else new
                for old, new in zip(pose, (height, yaw, right, left))
            ]
        )
        count = round(duration / WAYPOINT_SECONDS)
        u = np.arange(1, count + 1)[:, None] / count
        parameters.extend(pose + (target - pose) * u**2 * (3 - 2 * u))
        phases.extend([label] * count)
        pose = target

    move("Hold bottle", 0.65, left=16)
    lead = 0.003
    for i in range(4):
        z = tip_offset + min(i * stroke / 360, 1) * lead
        move("Approach cap", 0.45, height=z)
        move("Grasp cap", 0.45, right=8)
        move(
            f"Loosen cap  /  stroke {i + 1} of 4",
            1.45,
            yaw=first_yaw + stroke,
            height=z + lead * stroke / 360,
        )
        if i < 3:
            move("Open fingers", 0.40, right=30)
            move("Clear cap", 0.42, height=z + 0.025)
            move("Reset wrist", 1.10, yaw=first_yaw)
    move("Lift cap", 0.90, height=tip_offset + 0.055)
    move("Hold cap clear", 1.60)
    return np.array(parameters), phases


def targets(model, data, parameters):
    bottle = data.body("entity_aquafina_bottle").xpos.copy()
    cap = data.body("entity_aquafina_cap").xpos.copy()
    # Left tool approaches horizontally. Right tool points down, along the bottle axis.
    yaw = np.radians(-55)
    x = np.array([-np.sin(yaw), np.cos(yaw), 0])
    z = np.array([np.cos(yaw), np.sin(yaw), 0])
    left_orientation = Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z)))
    down = Rotation.from_euler("x", 180, degrees=True)
    xyz, orientations, jaws = [], [], []
    for height, yaw, right, left in parameters:
        xyz.append([bottle + [0, 0, 0.081], cap + [0, 0, height]])
        right_orientation = Rotation.from_euler("z", yaw, degrees=True) * down
        orientations.append([left_orientation.as_quat(), right_orientation.as_quat()])
        jaws.append(jaw_commands(left) + jaw_commands(right))
    times = np.arange(len(parameters)) * WAYPOINT_SECONDS
    arms, joints, _ = solve_plan(model, times, np.array(xyz), np.array(orientations))
    return arms, np.column_stack([joints, jaws])


def simulate(model, thread):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    params, phases = right_wrist_strokes()
    arms, commands = targets(model, data, params)
    actuator_ids = np.concatenate(
        [arm.act for arm in arms] + [arm.jaws for arm in arms]
    )
    arm_q = np.concatenate([arm.q for arm in arms])
    arm_v = np.concatenate([arm.v for arm in arms])
    motor_ids = actuator_ids[:14]
    data.qpos[arm_q] = commands[0, :14]
    data.ctrl[actuator_ids] = commands[0]
    mujoco.mj_forward(model, data)
    model.actuator_biasprm[motor_ids, 0] = data.qfrc_bias[arm_v]
    mujoco.mj_step(model, data, nstep=round(0.40 / model.opt.timestep))
    start = data.time
    kin = mujoco.MjData(model)
    release = ThreadRelease(model, thread)
    bottle = model.body("entity_aquafina_bottle").id
    cap = model.body("entity_aquafina_cap").id
    shell = model.geom("entity_aquafina_cap_shell").id
    neck = model.geom("entity_aquafina_neck").id
    pads = [model.geom("right_umi_" + finger + "_pad").id for finger in ("l", "r")]
    release_s = None
    final_thread_angle = None
    states, measurements = [], []
    for target in commands:
        kin.qpos[arm_q] = target[:14]
        mujoco.mj_forward(model, kin)
        model.actuator_biasprm[motor_ids, 0] = kin.qfrc_bias[arm_v]
        data.ctrl[actuator_ids] = target
        for _ in range(round(WAYPOINT_SECONDS / model.opt.timestep)):
            mujoco.mj_step(model, data)
            if release.update(data):
                release_s = data.time - start
                final_thread_angle = np.degrees(data.qpos[release.yaw])
        mujoco.mj_forward(model, data)
        if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
            raise RuntimeError("Unstable simulation")
        cap_axis = data.xmat[cap].reshape(3, 3)[:, 2]
        neck_axis = data.geom_xmat[neck].reshape(3, 3)[:, 2]
        neck_top = data.geom_xpos[neck] + neck_axis * model.geom_size[neck, 1]
        cosine = np.clip(cap_axis @ neck_axis, -1, 1)
        radius, half_height = model.geom_size[shell, :2]
        # Lowest cap point above the plane through the bottle mouth along the neck axis.
        gap = (
            (data.xpos[cap] - neck_top) @ neck_axis
            - half_height * abs(cosine)
            - radius * np.sqrt(1 - cosine**2)
        )
        pairs = data.contact.geom[data.contact.dist <= 0]
        cap_contacts = pairs[(pairs == shell).any(axis=1)]
        both_pads = all((cap_contacts == pad).any() for pad in pads)
        angle = (
            np.degrees(data.qpos[release.yaw])
            if release_s is None
            else final_thread_angle
        )
        tilt = np.degrees(np.arccos(np.clip(data.xmat[bottle, 8], -1, 1)))
        measurements.append(
            [
                data.time - start,
                angle,
                1000 * gap,
                tilt,
                both_pads,
                release_s is not None,
            ]
        )
        states.append(data.qpos.copy())
    observed = np.array(measurements)
    if release_s is None or observed[-1, 2] < 25 or not observed[-10:, 4].all():
        raise RuntimeError("The cap did not release and remain held clear of the neck")
    return np.array(states), observed, phases, release_s


def render(model, states, metrics, phases, folder):
    w, h = 448, 328
    wide, close = mujoco.MjvCamera(), mujoco.MjvCamera()
    wide.lookat[:], wide.azimuth, wide.elevation, wide.distance = (
        [0.24, 0, 0.88],
        211,
        -12,
        1.27,
    )
    close.lookat[:], close.azimuth, close.elevation, close.distance = (
        [0.43, 0, 0.835],
        25,
        -9,
        0.31,
    )
    opt = mujoco.MjvOption()
    opt.geomgroup[3:] = 0
    data = mujoco.MjData(model)
    latch = model.equality("cap_thread_engaged").id
    size = (2 * w + 4, h + 100)
    writer = imageio_ffmpeg.write_frames(
        str(folder / "cap-removal.mp4"),
        size,
        fps=20,
        codec="libx264",
        macro_block_size=1,
        output_params=["-crf", "19", "-movflags", "+faststart"],
        ffmpeg_log_level="error",
    )

    def label(frame, words, xy, scale, color, weight=1):
        cv2.putText(
            frame,
            words,
            xy,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            weight,
            cv2.LINE_AA,
        )

    writer.send(None)
    try:
        with mujoco.Renderer(model, height=h, width=w) as camera:
            for i in range(0, len(states), 2):
                t, angle, gap, tilt, contact, released = metrics[i]
                data.qpos[:] = states[i]
                data.eq_active[latch] = not released
                mujoco.mj_forward(model, data)
                frame = np.full((size[1], size[0], 3), [21, 32, 42], np.uint8)
                for x, cam, title in [
                    (0, wide, "HexFellow  /  scripted maneuver"),
                    (w + 4, close, "Cap and right fingertips"),
                ]:
                    camera.update_scene(data, camera=cam, scene_option=opt)
                    frame[34 : 34 + h, x : x + w] = camera.render()
                    label(frame, title, (x + 12, 24), 0.60, (235, 241, 243))
                label(frame, phases[i], (12, h + 61), 0.62, (151, 237, 216), 2)
                label(
                    frame,
                    f"Simulation time  {t:.1f} s",
                    (12, h + 87),
                    0.47,
                    (223, 232, 239),
                )
                state = "RELEASED" if released else "THREADED"
                label(
                    frame,
                    f"{state}    {min(angle, 360):.0f} / 360 deg",
                    (w + 16, h + 61),
                    0.61,
                    (255, 203, 137),
                    2,
                )
                label(
                    frame,
                    f"Clearance above bottle mouth   {max(0, gap):.0f} mm",
                    (w + 16, h + 87),
                    0.48,
                    (223, 232, 239),
                )
                writer.send(frame.tobytes())
                if i == 2 * ((len(states) - 1) // 2):
                    cv2.imwrite(
                        str(folder / "cap-clear.jpg"),
                        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                    )
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hunter-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fixture = json.loads((DEMO / "fixture.json").read_text())
    thread = dict(
        bottle_geometry="separate_neck", turns_to_release=1.0, lead_m_per_turn=0.003
    )
    fixture["cap_thread"] = thread
    with tempfile.TemporaryDirectory() as td:
        model = build(args.hunter_dir, fixture, Path(td) / "plant.xml")
    shift_support_height(model, fixture, -5)
    args.out.mkdir(parents=True, exist_ok=True)
    states, metrics, phases, release = simulate(model, thread)
    result = dict(
        input="scripted arm and jaw targets",
        bottle="free body; held by left tool",
        thread=thread,
        fixture_height_offset_mm=-5,
        release_s=release,
        final_clearance_above_mouth_mm=metrics[-1, 2],
        final_both_right_pads_touch_cap=bool(metrics[-1, 4]),
        maximum_bottle_tilt_deg=metrics[:, 3].max(),
        final_bottle_tilt_deg=metrics[-1, 3],
    )
    write_json(args.out / "result.json", result)
    render(model, states, metrics, phases, args.out)


if __name__ == "__main__":
    main()
