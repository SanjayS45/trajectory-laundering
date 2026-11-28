# Source this from the project root:   source env.sh
#
# Activates the venv and sets the variables the project uses. Safe to source
# repeatedly. Nothing here is secret; put your HuggingFace token in your shell
# profile or run `huggingface-cli login`, never in this file.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export PROJECT_ROOT

if [ ! -d "$PROJECT_ROOT/.venv" ]; then
    echo "no .venv yet -- create it with:"
    echo "  python3.13 -m venv .venv && .venv/bin/pip install numpy scipy mujoco imageio imageio-ffmpeg pandas pyarrow pytest pillow matplotlib mcap mcap-protobuf-support"
    return 1 2>/dev/null || exit 1
fi
# shellcheck disable=SC1091
source "$PROJECT_ROOT/.venv/bin/activate"

# Import the package without installing it.
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# MuJoCo offscreen rendering. macOS needs nothing set (verified). On a
# headless Linux box (lab machine, cloud VM) use EGL, or osmesa if no GPU.
if [ "$(uname)" = "Linux" ] && [ -z "$DISPLAY" ]; then
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi

# GenRobot / HuggingFace. The brief's 10Kh-RealOmin-OpenData set is no longer
# public. Gen-EgoData and Das_sample_mcap_data are ungated (no token needed):
# `python run_real.py --download N`. The large Gen-HumanEgo set is gated: accept
# its terms on huggingface.co, then `huggingface-cli login` (or export HF_TOKEN).
# Stream large sets: fetch a shard, process it, delete it.
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.hf_cache}"
export HF_HUB_DISABLE_TELEMETRY=1

echo "trajlaunder env ready  (python: $(python -V 2>&1), root: $PROJECT_ROOT)"
