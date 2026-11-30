#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
git submodule update --init --depth 1
cd work/hexfellow-deploy-106
uv python install 3.10
uv venv --python 3.10 --allow-existing .venv
uv pip install --python .venv/bin/python 'setuptools>=68,<82' wheel 'pybind11>=2.11,<4' 'hpp-fcl==2.4.4' 'numpy>=1.26,<2' cmeel-eigen
uv pip install --python .venv/bin/python --no-build-isolation -e '.[sim]' 'mcap>=1,<2' 'protobuf>=4,<7' 'av>=14,<17'
