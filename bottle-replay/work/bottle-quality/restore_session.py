"""Rebuild one previously filtered recording from its pinned MCAP objects and verify its audit."""

import argparse
import json
import tempfile
from pathlib import Path

from filter_cohort import Store, recordings, write_json
from filter_recordings import process

ROOT = Path(__file__).resolve().parents[2]
BUCKET = "gradient-umi-gripper-data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "session", help="Inventory ID, for example UMI006_20261121T191133Z"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="Parent folder for the rebuilt session"
    )
    parser.add_argument("--gcloud", default="gcloud")
    parser.add_argument(
        "--cache",
        type=Path,
        help="Optional checksum-verified local MCAP cache with flat filenames",
    )
    args = parser.parse_args()
    inventory = recordings(ROOT / "outputs/filtering-checkpoint/mcap-inventory.json")
    if args.session not in inventory:
        parser.error("Unknown recording ID")
    device, session = args.session.split("_")
    reference = ROOT / "outputs/full-cohort/sessions" / device / args.session
    if not (reference / "audit.json").is_file():
        parser.error("This session has no successful published source audit")
    expected = json.loads((reference / "audit.json").read_text())
    screen = json.loads((reference / "screen.json").read_text())
    objects = inventory[args.session]
    urls = [f"gs://{BUCKET}/{o['name']}" for o in objects]
    if (
        urls != screen["source_files"]
        or [o["generation"] for o in objects] != screen["source_generations"]
    ):
        raise ValueError("Published session does not match the pinned inventory")
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / args.session
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        stage = Path(tmp)
        store = Store(args.gcloud, BUCKET, args.cache)
        chunks = [
            store.fetch(obj, stage / f"{i}.mcap") for i, obj in enumerate(objects)
        ]
        rebuilt = stage / "completed"
        rebuilt.mkdir()
        audit = process(
            chunks, device, session, rebuilt, Path(__file__).with_name("evidence")
        )
        audit["source_files"] = urls
        # Historical audits predate retarget_input. Still compare every historical decision
        # and reject any other unexpected changes.
        comparable = dict(audit)
        if "retarget_input" not in expected:
            comparable.pop("retarget_input", None)
        if (
            comparable != expected
            or (rebuilt / "segments.csv").read_text()
            != (reference / "segments.csv").read_text()
        ):
            raise ValueError(
                "Rebuilt decisions differ from the published audit or segments"
            )
        write_json(rebuilt / "audit.json", audit)
        screen.update(retarget_input_status=audit["retarget_input"]["status"],
                      retarget_input_reason=audit["retarget_input"]["reason"])
        write_json(rebuilt / "screen.json", screen)
        rebuilt.rename(dest)
    print(
        f"{args.session}: verified {audit['paired_timestamps']} pose pairs. Outputs in {dest}."
    )


if __name__ == "__main__":
    main()
