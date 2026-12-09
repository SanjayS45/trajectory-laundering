"""maver-mac: run hexfellow-deploy's robot control on macOS.

The control, safety and robot-driver code is hexfellow-deploy's own, imported
unchanged. This package only supplies what macOS lacks: shared-memory topics
with a portable lock, a process runner, a few runtime compatibility shims
(see compat.py), Mac preflight checks, a read-only monitor, a web control panel
and a scripting API.
"""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
DEPLOY_ROOT = (PROJECT_ROOT.parent / "hexfellow-deploy-106").resolve()
