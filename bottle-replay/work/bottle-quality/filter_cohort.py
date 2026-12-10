"""Filter every session in a generation-pinned GCS inventory, with bounded prefetch."""

import argparse
import base64
import csv
import errno
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import google_crc32c
from faster_whisper import WhisperModel

from bottle_narration import screen_opening_first
from filter_recordings import NAME, process

FIELDS = ["session", "chunks", "filter_status", "task_hint", "task_evidence",
          "duration_s", "kept", "interpolated", "withheld_for_review", "review_events",
          "timeline_exported", "retarget_input_status", "retarget_input_reason", "error"]


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Store:
    def __init__(self, cli, bucket, cache):
        self.cli, self.bucket, self.cache = cli, bucket, cache
        self.lock = threading.Lock()
        self.token, self.refresh_at = "", 0

    def authorization(self):
        with self.lock:
            if time.monotonic() >= self.refresh_at:
                self.token = subprocess.check_output(
                    [self.cli, "auth", "print-access-token"], text=True
                ).strip()
                self.refresh_at = time.monotonic() + 2400
            return "Bearer " + self.token

    def fetch(self, obj, dest):
        cache_file = self.cache / obj["name"].replace("/", "_") if self.cache else None
        if cache_file and cache_file.is_file() and cache_file.stat().st_size == int(obj["size"]):
            checksum = google_crc32c.Checksum()
            with cache_file.open("rb") as src:
                for block in iter(lambda: src.read(1024*1024), b""):
                    checksum.update(block)
            if base64.b64encode(checksum.digest()).decode() == obj["crc32c"]:
                try:
                    os.link(cache_file, dest)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    shutil.copyfile(cache_file, dest)
                return dest
        url = ("https://storage.googleapis.com/download/storage/v1/b/" + self.bucket
               + "/o/" + quote(obj["name"], safe="") + "?alt=media&generation=" + obj["generation"])
        for attempt in range(5):
            try:
                req = Request(url, headers={"Authorization": self.authorization(), "Accept-Encoding": "identity"})
                checksum = google_crc32c.Checksum()
                with urlopen(req, timeout=90) as source, dest.open("wb") as out:
                    for block in iter(lambda: source.read(1024*1024), b""):
                        checksum.update(block)
                        out.write(block)
                if (dest.stat().st_size != int(obj["size"])
                        or base64.b64encode(checksum.digest()).decode() != obj["crc32c"]):
                    raise ValueError("GCS object length or CRC32C mismatch")
                return dest
            except Exception as exc:
                if attempt == 4:
                    raise
                if getattr(exc, "code", None) == 401:
                    with self.lock:
                        self.refresh_at = 0
                time.sleep(2**attempt)


def recordings(inventory):
    groups = defaultdict(list)
    for obj in json.loads(inventory.read_text()):
        parts = obj["name"].split("/")
        if len(parts) != 5 or parts[-1] != "data.mcap":
            continue
        match = NAME.fullmatch("_".join(parts[-4:]))
        if not match:
            raise ValueError(f"Unrecognized recording path {obj['name']}")
        device, session, _ = match.groups()
        groups[f"{device}_{session}"].append(obj)
    if not groups:
        raise ValueError("Empty MCAP inventory")
    for objs in groups.values():
        objs.sort(key=lambda obj: obj["name"])
        if len({o["name"] for o in objs}) != len(objs):
            raise ValueError("Duplicate inventory object")
    return groups


def order(groups, local):
    # Interleave devices so early checkpoints represent more than a single rig.
    by_device = defaultdict(list)
    for name in sorted(groups):
        by_device[name.split("_")[0]].append(name)
    mixed = [n for row in zip_longest(*by_device.values()) for n in row if n]
    def available(name):
        return local and all((local / o["name"].replace("/", "_")).is_file() for o in groups[name])
    return sorted(mixed, key=lambda n: not available(n))


def write_index(dest, rows):
    path = dest / "cohort.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))
    tmp.replace(path)


def filter_session(name, paths, objs, args, model, out):
    sources = [f"gs://{args.bucket}/{o['name']}" for o in objs]
    device, session = name.split("_")
    report = process(paths, device, session, out, args.evidence)
    report["source_files"] = sources
    write_json(out / "audit.json", report)
    counts = report["hand_samples"]
    if sum(counts.values()) != 2 * report["paired_timestamps"]:
        raise ValueError("Hand decisions do not cover all recorded poses")
    row = dict(session=name, chunks=len(objs), source_files=sources,
               source_generations=[o["generation"] for o in objs], filter_status="filtered",
               duration_s=report["duration_s"], kept=counts["observed"], interpolated=counts["estimated"],
               withheld_for_review=counts["review"], review_events=report["review_events"],
               timeline_exported=report["timeline_exported"], retarget_input_status=report["retarget_input"]["status"],
               retarget_input_reason=report["retarget_input"]["reason"])
    prior = args.prior / name / "screen.json" if args.prior else None
    try:
        if prior and prior.is_file() and (old := json.loads(prior.read_text()))["source_files"] == sources:
            hint, text, method = old["task_hint"], old["narration"], "previous_full_audio"
        else:
            hint, text, method = screen_opening_first(paths, model)
    except Exception as exc:
        hint, text, method = "unknown", "", "audio_error"
        row["error"] = str(exc)
    row.update(task_hint=hint, narration=text, task_evidence=method)
    write_json(out / "screen.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gcloud", default="gcloud")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).with_name("evidence"))
    args = parser.parse_args()
    groups = recordings(args.inventory)
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    store = Store(args.gcloud, args.bucket, args.cache)
    rows = {}
    for name, objs in groups.items():
        rows[name] = dict(session=name, chunks=len(objs), filter_status="pending")
        result = dest / name / "screen.json"
        if result.exists():
            row = json.loads(result.read_text())
            if row["source_generations"] != [o["generation"] for o in objs]:
                raise ValueError("Changed source for " + name)
            rows[name] = row
    write_index(dest, rows)
    todo = iter(n for n in order(groups, args.cache) if rows[n]["filter_status"] == "pending")
    model = WhisperModel(str(args.model), device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True)
    pending = deque()
    with tempfile.TemporaryDirectory(dir=dest) as work, ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            while len(pending) < 3:
                name = next(todo, None)
                if name is None:
                    break
                stage = Path(work) / name
                stage.mkdir()
                jobs = [pool.submit(store.fetch, obj, stage / f"{i}.mcap") for i, obj in enumerate(groups[name])]
                pending.append((name, stage, jobs))
            if not pending:
                break
            name, stage, jobs = pending.popleft()
            try:
                paths = [job.result() for job in jobs]
                out = stage / "result"
                out.mkdir()
                row = filter_session(name, paths, groups[name], args, model, out)
                out.rename(dest / name)
                rows[name] = row
            except Exception as exc:
                rows[name].update(filter_status="error", error=f"{type(exc).__name__}: {exc}",
                                  retarget_input_status="blocked", retarget_input_reason=str(exc))
                write_json(dest / f"{name}.error.json", rows[name])
                # Finish in-flight writes before releasing the session staging area.
                for job in jobs:
                    if not job.cancel():
                        job.exception()
            shutil.rmtree(stage)
            write_index(dest, rows)
            print(name, rows[name]["filter_status"], rows[name].get("task_evidence", ""), flush=True)
    return int(any(r["filter_status"] == "error" for r in rows.values()))


if __name__ == "__main__":
    raise SystemExit(main())
