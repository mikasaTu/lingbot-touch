#!/usr/bin/env bash
# Create a self-contained, isolated Python 3.11 virtual environment for LingBot-VLA + LingBot-Touch.
#
# Usage:
#   bash scripts/setup_env.sh [--venv /path/to/.venv] [--python python3.11] [--cuda cu124|cu121|cpu]
#
# Environment isolation guarantees:
#   1. Strips inherited PYTHONPATH / CONDA_PREFIX / PYTHONHOME and sets PYTHONNOUSERSITE=1 so
#      host/user site-packages cannot leak into the environment.
#   2. Pins the verified PyTorch 2.5.1 + transformers 4.51.3 + numpy 1.26.4 stack via constraints.txt.
#   3. Installs pinned lerobot (@0cf86487) with --no-deps so it cannot override torch/numpy/transformers.
#   4. Does NOT pip-install third_party/lingbot_touch (whose upstream pyproject.toml pins Python 3.12
#      and torch 2.11); lingbotvla imports third_party/lingbot_touch directly in-tree at runtime.
#   5. Requires no flash-attn build: joint & vision attention use exact PyTorch SDPA by default.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
TORCH_CUDA="${TORCH_CUDA:-cu124}"
LEROBOT_REV="0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)   VENV_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --cuda)   TORCH_CUDA="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

# Isolate build environment from any active conda/venv/user site-packages.
unset PYTHONPATH PYTHONHOME CONDA_PREFIX VIRTUAL_ENV LD_PRELOAD || true
export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    echo "[setup_env] $PYTHON_BIN not found; using uv to provision Python 3.11 into $VENV_DIR"
    uv venv --python 3.11 --seed "$VENV_DIR"
  else
    echo "[setup_env] ERROR: $PYTHON_BIN not found (install Python 3.11 or uv, or pass --python)." >&2
    exit 1
  fi
else
  PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  if [ "$PY_VER" != "3.11" ]; then
    echo "[setup_env] WARNING: expected Python 3.11, got $PY_VER ($PYTHON_BIN)." >&2
  fi
  if command -v uv >/dev/null 2>&1; then
    uv venv --python "$PYTHON_BIN" --seed "$VENV_DIR"
  else
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
fi

VENV_PY="$VENV_DIR/bin/python"
if command -v uv >/dev/null 2>&1; then
  PIP=(uv pip install --python "$VENV_PY")
else
  "$VENV_PY" -m pip install --upgrade pip setuptools wheel
  PIP=("$VENV_PY" -m pip install)
fi

case "$TORCH_CUDA" in
  cu124|cu121|cu118|cpu)
    TORCH_INDEX="https://download.pytorch.org/whl/$TORCH_CUDA"
    ;;
  *)
    echo "[setup_env] ERROR: unsupported --cuda value '$TORCH_CUDA' (choose cu124, cu121, cu118, or cpu)." >&2
    exit 2
    ;;
esac

echo "[setup_env] Installing PyTorch 2.5.1 ($TORCH_CUDA)..."
"${PIP[@]}" --index-url "$TORCH_INDEX" torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1

echo "[setup_env] Installing constrained requirements..."
"${PIP[@]}" -r "$REPO_ROOT/requirements.txt" -c "$REPO_ROOT/constraints.txt"

echo "[setup_env] Installing pinned lerobot ($LEROBOT_REV) without overriding constraints..."
"${PIP[@]}" --no-deps "git+https://github.com/huggingface/lerobot.git@${LEROBOT_REV}"

echo "[setup_env] Installing lingbotvla in editable mode (--no-deps)..."
"${PIP[@]}" --no-deps --no-build-isolation -e "$REPO_ROOT"

echo "[setup_env] Verifying isolated imports..."
PYTHONPATH="$REPO_ROOT" "$VENV_PY" - <<'PY'
import sys
import torch
import transformers
import lerobot
import lingbotvla
from lingbotvla.models.vla.pi0.lingbot_touch import LingBotTouchTokens, _import_lingbot
from lingbotvla.data.vla_data.lingbot_taxels import SAMPLING_ASSET
from lingbotvla.data.vla_data.xense_taxels import SENSORS
import os

load_ref, load_enc, enc_cfg = _import_lingbot("third_party/lingbot_touch")
assert os.path.isfile(SAMPLING_ASSET), f"Missing asset: {SAMPLING_ASSET}"
print(
    f"[setup_env] OK: python={sys.version.split()[0]} torch={torch.__version__} "
    f"cuda_avail={torch.cuda.is_available()} transformers={transformers.__version__} "
    f"sensors={len(SENSORS)}"
)
PY

echo "[setup_env] Done! Activate with: source "$VENV_DIR/bin/activate" (or use scripts/run_isolated.sh)"
