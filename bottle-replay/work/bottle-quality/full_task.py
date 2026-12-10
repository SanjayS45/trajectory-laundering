"""Join the full pose audit with native UMI force/angle samples and floor transforms."""

import csv
import json
from bisect import bisect_right
from itertools import groupby
from statistics import median

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from mcap.reader import make_reader

from audit import OUT, SIDES, SOURCE

SIGNALS = [
    ("forceN", "tip_{}_force_N"),
    ("encodersDeg", "jaw_{}_encoder_deg"),
]
TIP_COLS = [name.format(tip) for _, name in SIGNALS for tip in SIDES]
TF_FIELDS = [f"raw_floor_{axis}_m" for axis in "xyz"] + [
    f"raw_floor_q{axis}" for axis in "xyzw"
]
SENSOR_FIELDS = ["board", "seq", "force_version", *TIP_COLS]
POSE_FIELDS = [
    *TF_FIELDS,
    *[f"candidate_floor_{axis}_m" for axis in "xyz"],
    "position_status",
    "sensor_log_time_ns",
    "sensor_age_ms",
    *SENSOR_FIELDS,
]


def read_streams(paths):
    transforms = {}
    sensors = {side: {} for side in SIDES}
    for path in paths:
        tf_type = None
        with path.open("rb") as source:
            topics = ["/tf", "/left/sensors", "/right/sensors"]
            for schema, channel, message in make_reader(
                source, validate_crcs=True
            ).iter_messages(topics=topics):
                t = message.log_time
                if channel.topic == "/tf":
                    if tf_type is None:
                        pool = descriptor_pool.DescriptorPool()
                        for descriptor in descriptor_pb2.FileDescriptorSet.FromString(
                            schema.data
                        ).file:
                            pool.Add(descriptor)
                        tf_type = message_factory.GetMessageClass(
                            pool.FindMessageTypeByName(schema.name)
                        )
                    current = {}
                    for frame in tf_type.FromString(message.data).transforms:
                        side = frame.child_frame_id.removesuffix("_controller")
                        if side in SIDES and frame.parent_frame_id == "floor":
                            p, q = frame.translation, frame.rotation
                            if side in current:
                                raise ValueError(f"Duplicate {side} transform at {t}")
                            current[side] = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
                    if set(current) != set(SIDES) or t in transforms:
                        raise ValueError(
                            f"Missing or duplicate floor transforms at {t}"
                        )
                    transforms[t] = current
                else:
                    side = channel.topic.split("/")[1]
                    if t in sensors[side]:
                        raise ValueError(f"Duplicate {side} sensor timestamp {t}")
                    sample = json.loads(message.data)
                    sensors[side][t] = [
                        sample["board"],
                        sample["seq"],
                        sample["forceVersion"],
                        *sample["forceN"],
                        *sample["encodersDeg"],
                    ]
    return transforms, sensors


def floor_xyz(row, kind):
    # Raw tracking JSON axes become (z, -x, y) in the logger's /tf floor frame.
    xyz = [row[f"{kind}_{axis}_m"] for axis in "xyz"]
    if all(value == "" for value in xyz):
        return [None] * 3
    x, y, z = map(float, xyz)
    return [z, -x, y]


def join_poses(pose_rows, transforms, sensors):
    times = {side: sorted(samples) for side, samples in sensors.items()}
    max_ages = {
        side: 2 * median(b - a for a, b in zip(stamps, stamps[1:]))
        for side, stamps in times.items()
    }
    output = []
    for stamp, group in groupby(pose_rows, key=lambda row: int(row["log_time_ns"])):
        pair = list(group)
        if len(pair) != 2 or {row["hand"] for row in pair} != set(SIDES):
            raise ValueError(f"Expected a left and right pose at {stamp}")
        pair = {row["hand"]: row for row in pair}
        result = [stamp, pair["left"]["seconds_from_first_pose"]]
        for side in SIDES:
            row = pair[side]
            tf = transforms[stamp][side]
            q = [float(row[f"raw_q{i}"]) for i in range(4)]
            if tf != [*floor_xyz(row, "raw"), -q[3], q[1], -q[2], q[0]]:
                raise ValueError(
                    f"Unexpected tracking axes or quaternion convention at {stamp}"
                )
            result += [*tf, *floor_xyz(row, "candidate"), row["position_status"]]
            index = bisect_right(times[side], stamp) - 1
            past = times[side][index] if index >= 0 else None
            if past is None or stamp - past > max_ages[side]:
                result += [None] * (2 + len(SENSOR_FIELDS))
            else:
                result += [past, (stamp - past) / 1e6, *sensors[side][past]]
        output.append(result)
    if {r[0] for r in output} != set(transforms):
        raise ValueError("Pose export and MCAP transform times differ")
    return output


def export_csv(name, header, rows):
    with (OUT / name).open("w", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    report = json.loads((OUT / "audit.json").read_text())
    paths = [SOURCE / name for name in report["source_files"]]
    transforms, sensors = read_streams(paths)
    with (OUT / "bottle-poses.csv").open() as source:
        timeline = join_poses(csv.DictReader(source), transforms, sensors)
    paired_header = [
        "pose_log_time_ns",
        "seconds_from_first_pose",
        *[f"{side}_{field}" for side in SIDES for field in POSE_FIELDS],
    ]
    export_csv("bottle-full-timeline.csv", paired_header, timeline)
    origin = report["time_origin_ns"]
    native = sorted(
        (t, f"{(t - origin) / 1e9:.9f}", side, *values)
        for side in SIDES
        for t, values in sensors[side].items()
    )
    export_csv(
        "bottle-native-grippers.csv",
        ["sensor_log_time_ns", "seconds_from_first_pose", "hand", *SENSOR_FIELDS],
        native,
    )
    print(
        f"Exported {len(timeline)} paired poses and {len(native)} native gripper samples"
    )


if __name__ == "__main__":
    main()
