"""Load Raj's archive using the package layout its own relative imports expect."""
from importlib import import_module
from pathlib import Path
import sys
from zipfile import ZipFile


def load_driver(archive: Path, directory: Path):
    # Preserve driver source and its package-relative imports. This directory is private to one run.
    package = directory / "umi_replay_vendor"
    boards = package / "umi_gripper"
    boards.mkdir(parents=True)
    (package / "__init__.py").touch()
    with ZipFile(archive) as source:
        for entry in source.namelist():
            parts = Path(entry).parts
            if len(parts) != 2 or parts[0] != "umi_gripper_driver" or not entry.endswith(".py"):
                continue
            target = package if parts[1] == "umi_bridge.py" else boards
            (target / parts[1]).write_bytes(source.read(entry))
    sys.path.insert(0, str(directory))
    return import_module("umi_replay_vendor.umi_bridge"), import_module("umi_replay_vendor.umi_gripper.safety")
