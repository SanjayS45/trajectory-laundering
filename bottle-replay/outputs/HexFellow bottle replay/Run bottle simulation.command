#!/bin/zsh
set -eu
folder=${0:A:h}
root=${folder:h:h}
py="$root/work/hexfellow-deploy-106/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ ! -x "$py" ]]; then
  echo "First run ./scripts/setup-simulation.sh from the repository."
  exit 1
fi
if [[ "${1:-}" == "--from-raw" ]]; then
  raw="${UMI_MCAP_DIR:-$HOME/Downloads}"
  "$py" "$root/work/umi-clip/extract.py" "$raw"/C106a_UMI005_20261121T224016Z_*_data.mcap
  "$py" "$root/work/bottle-quality/audit.py"
  "$py" "$root/work/bottle-quality/full_task.py"
fi
"$py" "$folder/replay.py"
if [[ -f "$root/work/umi-clip/20261121T224016Z/meta.json" && -f "$root/work/umi-clip/20261121T224046Z/meta.json" ]]; then
  "$py" "$folder/render_video.py"
  open "$folder/Bottle replay.mp4"
else
  echo "Simulation complete. Open the 3D replay to inspect this run."
  echo "To render a new comparison MP4, unpack the camera inputs as described in README.md."
fi
