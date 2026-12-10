"""Restore unfinished retargeting inputs from pinned objects and verify the original pose decisions."""

import argparse
import csv
import gzip
import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from filter_cohort import Store, recordings, write_json
from filter_recordings import process

ROOT = Path(__file__).resolve().parents[2]


def restore(name, objects, store, out):
    dest = out / name
    if (dest / "timeline.csv.gz").is_file() and (dest / "audit.json").is_file():
        return
    device, session = name.split("_")
    reference = ROOT / "outputs/full-cohort/sessions" / device / name
    expected = json.loads((reference / "audit.json").read_text())
    published = json.loads((reference / "screen.json").read_text())
    urls = [f"gs://{store.bucket}/{obj['name']}" for obj in objects]
    if (
        urls != published["source_files"]
        or [obj["generation"] for obj in objects] != published["source_generations"]
    ):
        raise ValueError("Inventory differs from the published recording")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        chunks = [store.fetch(obj, tmp / f"{i}.mcap") for i, obj in enumerate(objects)]
        result = tmp / "result"
        result.mkdir()
        audit = process(
            chunks, device, session, result, Path(__file__).with_name("evidence")
        )
        audit["source_files"] = urls
        comparable = dict(audit)
        if "retarget_input" not in expected:
            comparable.pop("retarget_input")
        if (
            comparable != expected
            or (result / "segments.csv").read_text()
            != (reference / "segments.csv").read_text()
        ):
            raise ValueError("Rebuilt pose decisions differ from the published audit")
        write_json(result / "audit.json", audit)
        with (
            (result / "timeline.csv").open("rb") as src,
            gzip.open(result / "timeline.csv.gz", "wb", compresslevel=1) as dst,
        ):
            shutil.copyfileobj(src, dst)
        (result / "timeline.csv").unlink()
        (result / "poses.csv").unlink()
        result.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gcloud", default="gcloud")
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--report", type=Path, default=ROOT / "outputs/full-cohort/retargeting.csv"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = recordings(ROOT / "outputs/filtering-checkpoint/mcap-inventory.json")
    store = Store(args.gcloud, "gradient-umi-gripper-data", args.cache)
    with args.report.open() as f:
        names = [
            r["session"]
            for r in csv.DictReader(f)
            if r["full_path_input"] == "untested"
        ]
    names.sort(key=lambda n: sum(int(o["size"]) for o in groups[n]))
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(restore, n, groups[n], store, args.out): n for n in names}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
                print(i, len(names), jobs[job], "verified", flush=True)
            except Exception as exc:
                errors += 1
                print(
                    i,
                    len(names),
                    jobs[job],
                    "error",
                    str(exc),
                    file=sys.stderr,
                    flush=True,
                )
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
