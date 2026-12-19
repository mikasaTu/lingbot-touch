#!/usr/bin/env bash
# Portable closed-loop evaluation wrapper for UniVTAC (Isaac Sim env + isolated LingBot-VLA server env).
#
# Required environment variables:
#   UNIVTAC_REPO     Path to UniVTAC repository (contains scripts/eval_policy.py)
#   TASK             UniVTAC task name (e.g. grasp_classify, insert_tube, lift_can, ...)
#   CHECKPOINT       Path to exported HF checkpoint directory (hf_ckpt)
#
# Optional environment variables:
#   LINGBOT_VENV     Path to LingBot-VLA isolated venv (default: <repo>/.venv)
#   UNIVTAC_PYTHON   Python executable for UniVTAC / Isaac Sim (default: python)
#   NUM_EPISODES     Number of evaluation episodes (default: 20)
#   START_SEED       Starting evaluation seed (default: 1000000)
#   OUTPUT_DIR       Directory for runtime files and server logs (default: ./eval_runs/<TASK>)
#   RENDER_MODE      UniVTAC rendering mode: default | performance (default: default)
set -euo pipefail

: "${UNIVTAC_REPO:?Set UNIVTAC_REPO to the UniVTAC repository path}"
: "${TASK:?Set TASK to a UniVTAC task name}"
: "${CHECKPOINT:?Set CHECKPOINT to exported hf_ckpt directory}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export LINGBOT_VENV="${LINGBOT_VENV:-$REPO_ROOT/.venv}"
UNIVTAC_PYTHON="${UNIVTAC_PYTHON:-python}"
NUM_EPISODES="${NUM_EPISODES:-20}"
START_SEED="${START_SEED:-1000000}"
OUTPUT_DIR="${OUTPUT_DIR:-$PWD/eval_runs/$TASK}"
RENDER_MODE="${RENDER_MODE:-default}"

mkdir -p "$OUTPUT_DIR"

# Link policy adapter into UniVTAC/policy/lingbotvla_lt if not already linked.
POLICY_LINK="$UNIVTAC_REPO/policy/lingbotvla_lt"
POLICY_SRC="$REPO_ROOT/experiment/univtac/policy/lingbotvla_lt"
if [ ! -e "$POLICY_LINK" ]; then
  ln -s "$POLICY_SRC" "$POLICY_LINK"
fi

export HEADLESS=1
export PYTHONUNBUFFERED=1
export LINGBOT_CHECKPOINT="$CHECKPOINT"
export LINGBOT_RUNTIME_DIR="$OUTPUT_DIR"
export LINGBOT_SERVER_LOG="$OUTPUT_DIR/lingbot_server.log"

RENDER_ARGS=()
if [ "$RENDER_MODE" != "default" ]; then
  RENDER_ARGS=(--rendering_mode "$RENDER_MODE")
fi

cd "$UNIVTAC_REPO"
exec "$UNIVTAC_PYTHON" -u scripts/eval_policy.py   "$TASK" demo lingbotvla_lt/deploy   --start_seed "$START_SEED"   --total_num "$NUM_EPISODES"   "${RENDER_ARGS[@]}"
