#!/bin/zsh
set -eu
folder=${0:A:h}
root=${folder:h:h}
viewer="$root/.viewer/bin/mjpython"
if [[ ! -x "$viewer" ]]; then viewer="$root/work/hexfellow-deploy-106/.venv/bin/mjpython"; fi
if [[ ! -x "$viewer" ]]; then
  echo "First follow the interactive viewer setup in README.md."
  exit 1
fi
exec "$viewer" "$folder/view_sim.py"
