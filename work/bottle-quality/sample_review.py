"""Render a small, blinded wrist-camera review set from a screened cohort."""

import argparse
import csv
import json
import random
import subprocess
import tempfile
import wave
import zipfile
from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from mcap.reader import make_reader
from PIL import Image, ImageOps

CAMERAS = {"/left/camera/video": "left", "/right/camera/video": "right"}
MIC = "/audio/mic"
NS = 1_000_000_000
FPS = 15
RATE = 48000


def select(cohort, per_group, seed):
    rng = random.Random(seed)
    groups = defaultdict(lambda: defaultdict(list))
    for screen in sorted(cohort.glob("*/screen.json")):
        row = json.loads(screen.read_text())
        if row["filter_status"] == "filtered":
            groups["task_" + row["task_hint"]][screen].append(("", None))
        elif row["filter_status"] != "filtered_candidate":
            groups[row["task_hint"]][screen].append(("", None))
            continue
        with (screen.parent / "segments.csv").open() as f:
            for segment in csv.DictReader(f):
                start = float(segment["first_sample_s"])
                stop = float(segment["last_sample_s"])
                groups[segment["filter_action"]][screen].append(
                    (segment["hand"], (start, stop))
                )
    selected = []
    for label, sessions in sorted(groups.items()):
        # Sample sessions before intervals so fragmented recordings cannot dominate.
        devices = defaultdict(list)
        for screen in sessions:
            devices[screen.parent.name.split("_")[0]].append(screen)
        candidates = []
        while devices and len(candidates) < per_group:
            for device in rng.sample(sorted(devices), len(devices)):
                chosen = rng.choice(devices[device])
                candidates.append(chosen)
                devices[device].remove(chosen)
                if not devices[device]:
                    del devices[device]
                if len(candidates) == per_group:
                    break
        for screen in candidates:
            hand, interval = rng.choice(sessions[screen])
            selected.append((screen, label, hand, interval))
    rng.shuffle(selected)
    return selected


def sources(row, scratch, cli):
    result = []
    for i, source in enumerate(row["source_files"]):
        if source.startswith("gs://"):
            path = scratch / f"chunk-{i}.mcap"
            subprocess.run([cli, "storage", "cp", "--quiet", source, str(path)], check=True)
        else:
            path = Path(source)
        result.append(path)
    return result


def extent(path):
    with path.open("rb") as f:
        stats = make_reader(f).get_summary().statistics
        return stats.message_start_time, stats.message_end_time


def proto_type(schema):
    pool = descriptor_pool.DescriptorPool()
    for desc in descriptor_pb2.FileDescriptorSet.FromString(schema.data).file:
        pool.Add(desc)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName(schema.name))


def camera_frame(frame, side, start, stop, images):
    if frame.pts is None:
        return
    stamp = frame.pts
    if start - NS // 4 <= stamp < stop:
        cell = ImageOps.contain(frame.to_image(), (384, 240))
        images[side].append((stamp, cell))


def decode(path, start, stop, images, audio):
    decoders = {}
    messages = {}
    with path.open("rb") as f:
        for schema, channel, msg in make_reader(f).iter_messages(
            topics=[*CAMERAS, MIC], ending_before=stop
        ):
            if schema.name not in messages:
                messages[schema.name] = proto_type(schema)
            obj = messages[schema.name].FromString(msg.data)
            if channel.topic == MIC:
                if (obj.format, obj.sample_rate, obj.number_of_channels) != ("pcm-s16", RATE, 1):
                    raise ValueError("Unexpected microphone format")
                values = np.frombuffer(obj.data, dtype="<i2")
                pos = round((msg.log_time - start) * RATE / NS)
                lo, hi = max(pos, 0), min(pos + len(values), len(audio))
                if hi > lo:
                    audio[lo:hi] = values[lo-pos:hi-pos]
                continue
            side = CAMERAS[channel.topic]
            if side not in decoders:
                decoders[side] = av.CodecContext.create("hevc", "r")
                decoders[side].thread_count = 1
            pkt = av.Packet(obj.data)
            pkt.pts = msg.log_time
            pkt.time_base = Fraction(1, NS)
            try:
                frames = decoders[side].decode(pkt)
            except av.error.InvalidDataError:
                continue
            for frame in frames:
                camera_frame(frame, side, start, stop, images)
    for side, decoder in decoders.items():
        for frame in decoder.decode(None):
            camera_frame(frame, side, start, stop, images)


def render(paths, extents, start, stop, output, scratch):
    frames = max(1, int((stop - start) * FPS / NS))
    audio = np.zeros(round(frames * RATE / FPS), dtype="<i2")
    images = {side: [] for side in CAMERAS.values()}
    for path, (lo, hi) in zip(paths, extents):
        if hi >= start - NS // 4 and lo < stop:
            decode(path, start, stop, images, audio)
    if not any(images.values()):
        raise ValueError(f"No wrist camera frames available for {output.name}")
    for views in images.values():
        views.sort(key=lambda pair: pair[0])
    wav = scratch / "mic.wav"
    with wave.open(str(wav), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", ""))
        stream.writeframes(audio.tobytes())
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "768x240", "-r", str(FPS),
           "-i", "pipe:0", "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i in range(frames):
            t = start + i * NS // FPS
            canvas = Image.new("RGB", (768, 240))
            for side, x in (("left", 0), ("right", 384)):
                views = images[side]
                j = bisect_right(views, t, key=lambda pair: pair[0]) - 1
                if j >= 0 and t - views[j][0] <= NS // 4:
                    cell = views[j][1]
                    canvas.paste(cell, (x + (384-cell.width)//2, (240-cell.height)//2))
            encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed to encode " + output.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--per-group", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--seed", type=int, default=106)
    parser.add_argument("--gcloud", default="gcloud")
    args = parser.parse_args()
    if args.per_group < 1 or args.seconds < 1:
        parser.error("Use at least one clip per group and at least one second per clip.")
    samples = select(args.cohort, args.per_group, args.seed)
    if not samples:
        parser.error("No completed sessions in the cohort.")
    args.out.mkdir(parents=True, exist_ok=False)
    key = []
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        root = Path(temp)
        review = root / "review"
        review.mkdir()
        by_session = defaultdict(list)
        for number, (screen, label, hand, interval) in enumerate(samples, 1):
            by_session[screen].append((f"clip-{number:02d}", label, hand, interval))
        for screen, windows in by_session.items():
            row = json.loads(screen.read_text())
            with tempfile.TemporaryDirectory(dir=root) as staging:
                scratch = Path(staging)
                paths = sources(row, scratch, args.gcloud)
                bounds = [extent(p) for p in paths]
                lo, hi = min(x[0] for x in bounds), max(x[1] for x in bounds)
                audit = screen.parent / "audit.json"
                origin = json.loads(audit.read_text())["time_origin_ns"] if audit.exists() else lo
                for clip, label, hand, interval in windows:
                    center = origin + round(sum(interval) * NS / 2) if interval else (lo + hi) // 2
                    width = round(args.seconds * NS)
                    start = max(lo, min(center - width // 2, hi - width))
                    stop = min(start + width, hi)
                    render(paths, bounds, start, stop, review / (clip + ".mp4"), scratch)
                    key.append((clip, row["session"], label, hand, (start-origin)/NS, (stop-origin)/NS, interval))
        with (review / "review.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["clip", "task (bottle / other / unsure)", "hand", "clip time (s)", "visible movement or interruption", "confidence or uncertainty"])
            for clip, *_ in sorted(key):
                w.writerow([clip, "", "", "", "", ""])
        (review / "Read me.txt").write_text(
            "Both wrist cameras and the microphone are from the original recording. Left wrist is on the left. "
            "Watch each clip before comparing notes. Record the task and timestamp any physical movement, hold, "
            "or visible interruption per hand in review.csv. If the view is unclear, write unsure. "
            "A smooth image alone cannot verify a 3D wrist position.\n"
        )
        with zipfile.ZipFile(args.out / "Blinded wrist clips.zip", "w") as archive:
            for path in sorted(review.iterdir()):
                archive.write(path, path.name)
    with (args.out / "answer-key.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "session", "selection_group", "hand", "clip_start_s", "clip_end_s", "sampled_interval_s"])
        w.writerows(sorted(key))


if __name__ == "__main__":
    main()
