"""Extract a short, published kept-only interval from each partial recording using indexed GCS ranges."""

import argparse
import csv
import json
import struct
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from mcap.reader import make_reader
from mcap.writer import Writer
from filter_cohort import Store, recordings
from filter_recordings import POSE_FIELDS, SIDES, read_poses
from full_task import join_poses, read_streams

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work/umi-demo"))
from clip_screen import paired_intervals  # noqa: E402 (sibling project directory)


def get_range(store, obj, start, end):
    size = int(obj["size"])
    url = (
        "https://storage.googleapis.com/download/storage/v1/b/"
        + store.bucket
        + "/o/"
        + quote(obj["name"], safe="")
        + "?alt=media&generation="
        + obj["generation"]
    )
    for attempt in range(4):
        try:
            request = Request(
                url,
                headers={
                    "Authorization": store.authorization(),
                    "Range": f"bytes={start}-{end - 1}",
                    "Accept-Encoding": "identity",
                },
            )
            with urlopen(request, timeout=45) as resp:
                if (
                    resp.status != 206
                    or resp.headers.get("Content-Range")
                    != f"bytes {start}-{end - 1}/{size}"
                ):
                    raise ValueError(
                        "GCS range or object size differs from the pinned inventory"
                    )
                data = resp.read()
            if len(data) != end - start:
                raise ValueError("Incomplete byte range")
            return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def copy_window(store, obj, low, high, dest):
    size = int(obj["size"])
    start = max(0, size - 65536)
    tail = get_range(store, obj, start, size)
    if tail[-8:] != b"\x89MCAP0\r\n" or tail[-37] != 2:
        raise ValueError("Invalid indexed MCAP footer")
    summary_start = struct.unpack_from("<Q", tail, len(tail) - 28)[0]
    if not 0 < summary_start < size - 37:
        raise ValueError("Missing MCAP summary")
    with tempfile.TemporaryFile() as sparse:
        sparse.write(tail[-8:])
        sparse.seek(start)
        sparse.write(tail)
        if summary_start < start:
            sparse.seek(summary_start)
            sparse.write(get_range(store, obj, summary_start, start))
        sparse.seek(0)
        reader = make_reader(sparse, validate_crcs=True)
        info = reader.get_summary()
        chunks = [
            c
            for c in info.chunk_indexes
            if c.message_end_time >= low and c.message_start_time <= high
        ]
        if (
            not chunks
            or min(c.message_start_time for c in chunks) > low
            or max(c.message_end_time for c in chunks) < high
        ):
            return False
        a = min(c.chunk_start_offset for c in chunks)
        b = max(c.chunk_start_offset + c.chunk_length for c in chunks)
        sparse.seek(a)
        sparse.write(get_range(store, obj, a, b))
        channels, schemas = {}, {}
        topics = ["/tracking/poses", "/tf", "/left/sensors", "/right/sensors"]
        with dest.open("wb") as out:
            writer = Writer(out)
            writer.start()
            for schema, channel, msg in reader.iter_messages(
                topics=topics, starting_at=low, ending_at=high
            ):
                if channel.id not in channels:
                    if schema is not None and schema.id not in schemas:
                        schemas[schema.id] = writer.register_schema(
                            schema.name, schema.encoding, schema.data
                        )
                    channels[channel.id] = writer.register_channel(
                        channel.topic,
                        channel.message_encoding,
                        schemas.get(channel.schema_id, 0),
                    )
                writer.add_message(
                    channels[channel.id],
                    msg.log_time,
                    msg.data,
                    msg.publish_time,
                    msg.sequence,
                )
            writer.finish()
    return True


def object_time(obj):
    stamp = obj["name"].split("/")[-2]
    return (
        datetime.strptime(stamp, "%Y%m%dT%H%M%SZ")
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )


def published_spans(name, objects, store):
    device, session = name.split("_")
    source = ROOT / "outputs/full-cohort/sessions" / device / name
    audit = json.loads((source / "audit.json").read_text())
    published = json.loads((source / "screen.json").read_text())
    if [o["generation"] for o in objects] != published["source_generations"] or audit[
        "source_files"
    ] != ["gs://" + store.bucket + "/" + o["name"] for o in objects]:
        raise ValueError("Published source differs from the pinned inventory")
    with (source / "segments.csv").open() as f:
        segments = list(csv.DictReader(f))
    for r in segments:
        if r["filter_action"] == "interpolated":
            r["filter_action"] = "withheld_for_review"
    spans = list(paired_intervals(segments, audit["paired_timestamps"]))
    return audit["time_origin_ns"], spans


def extract(
    name, objects, store, out, alternate=False, *, source=None, max_attempts=None
):
    dest = out / name
    if (dest / "source.json").is_file():
        return
    device, session = name.split("_")
    origin, spans = (
        source if source is not None else published_spans(name, objects, store)
    )
    if not spans:
        raise ValueError("No kept-only window")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        # Try earlier windows first, then a second point for a clip spanning a chunk boundary.
        starts = []
        if alternate:
            spans = sorted(spans, key=lambda span: span[1] - span[0], reverse=True)
        for lo, hi, _ in spans:
            if hi - lo >= 0.45:
                width = min(1.0, hi - lo - 0.34)
                for fraction in (0.8, 0.2, 0.5) if alternate else (0.4, 0.7, 0.1):
                    start = lo + 0.18 + fraction * (hi - lo - width - 0.34)
                    starts.append((start, start + width, lo, hi))
        for start, end, accepted_start, accepted_end in starts[:max_attempts]:
            low = origin + round(start * 1e9)
            high = origin + round(end * 1e9)
            # Use an actual indexed chunk covering the complete window with sensor pre-roll.
            files = sorted(
                objects, key=lambda o: abs(object_time(o) + 15 - (low + high) * 0.5e-9)
            )
            part = tmp / "window.mcap"
            for obj in files[:2]:
                if copy_window(store, obj, low - 150_000_000, high + 100_000_000, part):
                    break
            else:
                continue
            try:
                poses, _, _ = read_poses([part], device, session)
                tf, sensors = read_streams([part])
            except ValueError as exc:
                if max_attempts and (
                    str(exc).startswith("No tracking poses")
                    or "floor transforms" in str(exc)
                ):
                    continue
                raise
            paired = []
            for stamp, pose in poses:
                if not low <= stamp <= high:
                    continue
                for side in SIDES:
                    obs = pose[side]
                    if not obs["locked"]:
                        raise ValueError(
                            "Untracked pose inside a published kept-only window"
                        )
                    row = dict(
                        log_time_ns=stamp,
                        seconds_from_first_pose=(stamp - origin) / 1e9,
                        hand=side,
                        position_status="observed",
                    )
                    for axis in "xyz":
                        row["raw_" + axis + "_m"] = row["candidate_" + axis + "_m"] = (
                            obs[axis]
                        )
                    for i, q in enumerate(obs["q"]):
                        row["raw_q" + str(i)] = q
                    paired.append(row)
            if (
                len(paired) < 4
                or (paired[-1]["log_time_ns"] - paired[0]["log_time_ns"]) * 1e-9
                < end - start - 0.04
            ):
                continue
            try:
                joined = join_poses(
                    paired, {k: v for k, v in tf.items() if low <= k <= high}, sensors
                )
            except (KeyError, ValueError, ArithmeticError):
                if max_attempts:
                    continue
                raise
            stage = tmp / "ready"
            stage.mkdir()
            with (stage / "timeline.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "pose_log_time_ns",
                        "seconds_from_first_pose",
                        *[s + "_" + k for s in SIDES for k in POSE_FIELDS],
                    ]
                )
                writer.writerows(joined)
            (stage / "source.json").write_text(
                json.dumps(
                    dict(
                        session=name,
                        object=obj["name"],
                        generation=obj["generation"],
                        start_s=joined[0][1],
                        end_s=joined[-1][1],
                        samples=len(joined),
                        recording_origin_ns=origin,
                        accepted_start_s=accepted_start,
                        accepted_end_s=accepted_end,
                    )
                )
            )
            stage.rename(dest)
            return
    raise ValueError("No sampled window fully covered by one pinned MCAP object")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gcloud", default="gcloud")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--unconfirmed",
        type=Path,
        help="Probe a different region for earlier windows without a passing pair",
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    store = Store(args.gcloud, "gradient-umi-gripper-data", None)
    groups = recordings(ROOT / "outputs/filtering-checkpoint/mcap-inventory.json")
    with (ROOT / "outputs/full-cohort/clip-screen.csv").open() as f:
        names = [
            r["session"]
            for r in csv.DictReader(f)
            if r["clip_source_status"] == "partial_position_candidate"
        ][: args.limit]
    if args.unconfirmed:
        names = [
            n
            for n in names
            if (args.unconfirmed / n / "clip-ik.json").is_file()
            and json.loads((args.unconfirmed / n / "clip-ik.json").read_text())[
                "clip_test"
            ]
            != "has_kinematic_clip"
        ]
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(
                extract, n, groups[n], store, args.out, bool(args.unconfirmed)
            ): n
            for n in names
        }
        for i, f in enumerate(as_completed(jobs), 1):
            try:
                f.result()
                print(i, jobs[f], "verified", flush=True)
            except Exception as exc:
                errors += 1
                print(i, jobs[f], "error", repr(exc), flush=True)
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
