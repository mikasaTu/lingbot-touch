#!/usr/bin/env bash
# Run any command inside the repository's isolated virtual environment without host Python leakage.
#
# Usage:
#   bash scripts/run_isolated.sh python experiment/univtac/export_hf.py <run_dir> <step>
#   VENV_DIR=/custom/venv bash scripts/run_isolated.sh python ...
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[run_isolated] Virtual environment not found at $VENV_DIR. Run: bash scripts/setup_env.sh" >&2
  exit 1
fi

unset PYTHONHOME CONDA_PREFIX LD_PRELOAD || true
export VIRTUAL_ENV="$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"
export PYTHONPATH="$REPO_ROOT"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

exec "$@"
