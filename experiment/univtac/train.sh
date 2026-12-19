#!/usr/bin/env bash
# Portable multi-GPU launcher for LingBot-VLA + LingBot-Touch on UniVTAC.
#
# Required environment variables:
#   MODEL_PATH       Path to pretrained lingbot-vla-4b directory
#   TOKENIZER_PATH   Path to Qwen2.5-VL-3B-Instruct directory
#   DATA_DIR         Prepared UniVTAC directory (contains train/index.json and norm_stats.json)
#   OUTPUT_DIR       Directory for checkpoints and logs
#
# Optional environment variables:
#   CONFIG           YAML config (default: configs/vla/univtac_lt.yaml)
#   TOUCH_BUNDLE     Path to lingbot-touch-tiny bundle (overrides config if set)
#   VENV_DIR         Isolated Python venv directory (default: <repo>/.venv if present)
#   NPROC_PER_NODE   Number of GPUs (default: auto-detected via CUDA_VISIBLE_DEVICES / nvidia-smi)
#   MASTER_PORT      DDP rendezvous port (default: random in 29000..30999)
#   KEEP_STEPS       Space-separated milestone steps to retain if PRUNE_CKPTS=1 (default: "10000 20096")
#   PRUNE_CKPTS      Set to 1 to run prune_ckpts.py in the background (default: 0)
#   EXTRA_ARGS       Additional CLI arguments passed to train_lingbotvla.py
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to lingbot-vla-4b directory}"
: "${TOKENIZER_PATH:?Set TOKENIZER_PATH to Qwen2.5-VL-3B-Instruct directory}"
: "${DATA_DIR:?Set DATA_DIR to prepared UniVTAC directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR for checkpoints and logs}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG="${CONFIG:-configs/vla/univtac_lt.yaml}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"

if [ -x "$VENV_DIR/bin/python" ]; then
  export PATH="$VENV_DIR/bin:$PATH"
fi

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [ -z "${NPROC_PER_NODE:-}" ]; then
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NPROC_PER_NODE="$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)"
  else
    NPROC_PER_NODE="$(nvidia-smi -L | wc -l)"
  fi
fi
MASTER_PORT="${MASTER_PORT:-$((29000 + RANDOM % 2000))}"

mkdir -p "$OUTPUT_DIR"
cd "$REPO_ROOT"

ARGS=(
  tasks/vla/train_lingbotvla.py "$CONFIG"
  --model.model_path "$MODEL_PATH"
  --model.tokenizer_path "$TOKENIZER_PATH"
  --data.train_path "$DATA_DIR/train"
  --data.norm_stats_file "$DATA_DIR/norm_stats.json"
  --train.output_dir "$OUTPUT_DIR"
)
if [ -n "${TOUCH_BUNDLE:-}" ]; then
  ARGS+=(--train.lingbot_touch.bundle "$TOUCH_BUNDLE")
fi
if [ -n "${EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  ARGS+=($EXTRA_ARGS)
fi

PRUNER=""
if [ "${PRUNE_CKPTS:-0}" = "1" ]; then
  KEEP_STEPS="${KEEP_STEPS:-10000 20096}"
  # shellcheck disable=SC2086
  python experiment/univtac/prune_ckpts.py     --ckpt-dir "$OUTPUT_DIR/checkpoints"     --world "$NPROC_PER_NODE"     --keep $KEEP_STEPS     --interval 300 &
  PRUNER=$!
  trap 'kill "$PRUNER" 2>/dev/null || true' EXIT TERM
fi

python -m torch.distributed.run   --nnodes="${NNODES:-1}"   --nproc-per-node="$NPROC_PER_NODE"   --node-rank="${NODE_RANK:-0}"   --master-addr="${MASTER_ADDR:-127.0.0.1}"   --master-port="$MASTER_PORT"   "${ARGS[@]}"
