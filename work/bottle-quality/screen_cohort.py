"""Screen session audio one recording at a time and filter the bottle candidates."""

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from bottle_narration import screen
from filter_recordings import NAME, discover, process


def session_sources(source, cli):
    if not source.startswith("gs://"):
        return discover([Path(source)])
    # Ask for MCAPs only; the source can have thousands of sibling manifest/marker files.
    output = subprocess.run(
        [cli, "storage", "ls", source.rstrip("/") + "/**/data.mcap"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    groups = defaultdict(lambda: defaultdict(list))
    for line in output.stdout.splitlines():
        uri = line.strip()
        if not uri.startswith(source.rstrip("/") + "/"):
            continue
        parts = urlsplit(uri).path.split("/")
        match = NAME.fullmatch("_".join(parts[-4:]))
        if match:
            device, session, chunk = match.groups()
            groups[(device, session)][chunk].append(uri)
    if not groups:
        raise ValueError("No UMI session MCAPs found under the specified prefix")
    return groups


def local_chunks(chunks, scratch, cli):
    files, original = [], []
    for chunk, sources in sorted(chunks.items()):
        if len(sources) != 1:
            raise ValueError(f"Duplicate files for chunk {chunk}")
        source = sources[0]
        if isinstance(source, Path):
            local = source
        else:
            local = scratch / chunk / "data.mcap"
            local.parent.mkdir()
            subprocess.run(
                [cli, "storage", "cp", "--quiet", source, str(local)], check=True
            )
        files.append(local)
        original.append(str(source))
    return files, original


def write_index(dest, groups):
    fields = [
        "session",
        "chunks",
        "task_hint",
        "filter_status",
        "duration_s",
        "kept",
        "interpolated",
        "withheld_for_review",
        "error",
    ]
    tmp = dest / "cohort.csv.tmp"
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for (device, session), chunks in sorted(groups.items()):
            name = f"{device}_{session}"
            key = dest / name / "screen.json"
            row = dict(session=name, chunks=len(chunks), filter_status="pending")
            if key.exists():
                row.update(json.loads(key.read_text()))
            elif (dest / f"{name}.error.json").exists():
                row.update(json.loads((dest / f"{name}.error.json").read_text()))
            w.writerow(row)
    tmp.replace(dest / "cohort.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Local UMI folder or a gs:// course prefix")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="New output or same cohort to resume"
    )
    parser.add_argument("--gcloud", default="gcloud")
    parser.add_argument(
        "--evidence", type=Path, default=Path(__file__).with_name("evidence")
    )
    args = parser.parse_args()
    groups = session_sources(args.source, args.gcloud)
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(args.model),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        local_files_only=True,
    )
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    # Avoid confusing outputs from different source trees or processing settings on resume.
    settings = dict(
        source=args.source
        if args.source.startswith("gs://")
        else str(Path(args.source).resolve()),
        model=str(args.model.resolve()),
        evidence=str(args.evidence.resolve()),
    )
    config = dest / "source.json"
    if config.exists():
        if json.loads(config.read_text()) != settings:
            parser.error(
                "This output belongs to a different input or model; choose a new directory."
            )
    else:
        config.write_text(json.dumps(settings, indent=2))
    write_index(dest, groups)
    failed = False
    for (device, session), chunks in sorted(groups.items()):
        name = f"{device}_{session}"
        final = dest / name
        sources = [str(p) for _, paths in sorted(chunks.items()) for p in paths]
        if (final / "screen.json").exists():
            prior = json.loads((final / "screen.json").read_text())
            if prior["source_files"] != sources:
                print(
                    f"{name}: chunk list changed; use a fresh output directory",
                    file=sys.stderr,
                )
                failed = True
            continue
        try:
            with TemporaryDirectory(dir=dest) as temp:
                scratch = Path(temp)
                paths, sources = local_chunks(chunks, scratch, args.gcloud)
                hint, transcript = screen(paths, model)
                out = scratch / "result"
                out.mkdir()
                row = dict(
                    session=name,
                    chunks=len(chunks),
                    task_hint=hint,
                    narration=transcript,
                    source_files=sources,
                    filter_status="task_review",
                )
                if hint == "bottle_candidate":
                    result = process(paths, device, session, out, args.evidence)
                    result["source_files"] = sources
                    (out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
                    n = result["hand_samples"]
                    row.update(
                        filter_status="filtered_candidate",
                        duration_s=result["duration_s"],
                        kept=n["observed"],
                        interpolated=n["estimated"],
                        withheld_for_review=n["review"],
                    )
                (out / "screen.json").write_text(json.dumps(row, indent=2) + "\n")
                out.rename(final)
        except Exception as exc:
            failed = True
            (dest / f"{name}.error.json").write_text(
                json.dumps(dict(filter_status="error", error=str(exc)))
            )
        write_index(dest, groups)
        print(name, flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
