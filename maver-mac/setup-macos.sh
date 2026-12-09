#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
deploy_dir="$(dirname -- "$project_dir")/hexfellow-deploy-106"

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "Run setup from a native arm64 terminal on an Apple Silicon Mac." >&2
    exit 1
fi
if [[ ! -f "$deploy_dir/setup.py" || ! -f "$deploy_dir/configs/simulation.yaml" ]]; then
    echo "Missing hexfellow-deploy-106 next to maver-mac. Use the full repository checkout." >&2
    exit 1
fi
if ! xcrun --find clang++ >/dev/null 2>&1; then
    echo "Install the Xcode Command Line Tools with xcode-select --install, then rerun setup." >&2
    exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "Install uv and make sure it is on PATH, then rerun setup." >&2
    exit 1
fi

cd -- "$project_dir"
python="$project_dir/.venv/bin/python"
if [[ ! -d .venv ]]; then
    uv venv --python 3.10 .venv
fi
if ! "$python" -c 'import platform, sys; sys.exit(not (sys.version_info[:2] == (3, 10) and platform.machine() == "arm64"))'; then
    echo "Move the existing .venv aside and rerun setup to create a native Python 3.10 environment." >&2
    exit 1
fi

# Build deploy against the Eigen and FCL headers in the final environment.
uv pip install --python "$python" 'setuptools>=68,<82' wheel 'pybind11>=2.11,<4' \
    'cmeel-eigen>=3.4,<3.5' 'hpp-fcl==2.4.4' 'numpy>=1.26,<2'
env -u CPLUS_INCLUDE_PATH -u LIBRARY_PATH uv pip install --python "$python" \
    --no-build-isolation-package hexfellow-deploy -e "$deploy_dir[sim]" -e "$project_dir[dev,replay]"

"$python" -c 'import _hexfellow_collision_kernel, hex_device, mujoco, pinocchio'
echo "Setup complete. From maver-mac, run .venv/bin/python -m pytest -q"
