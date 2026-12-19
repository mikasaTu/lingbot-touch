#!/usr/bin/env bash
# Portable multi-GPU launcher for LingBot-VLA (+ LingBot-Touch) on dual-arm x2robot tasks.
#
# Required environment variables:
#   TASK             Task name (used for data_name=x2robot_<TASK>)
#   MODEL_PATH       Path to pretrained lingbot-vla-4b directory
#   TOKENIZER_PATH   Path to Qwen2.5-VL-3B-Instruct directory
#   DATA_DIR         Converted task dataset directory (contains train/index.json and norm_stats.json)
#   OUTPUT_DIR       Directory for checkpoints and logs
#
# Optional environment variables:
#   CONFIG           YAML config (default: configs/vla/x2robot_lt.yaml; alternatives: x2robot_rt.yaml,
#                    x2robot_rt_still.yaml, x2robot_nt.yaml)
#   NORM_STATS_FILE  Path to norm_stats.json (default: $DATA_DIR/norm_stats.json)
#   TOUCH_BUNDLE     Path to lingbot-touch-tiny bundle (overrides config if set and config enables touch)
#   KEEP_FILE        Optional static-frame filter JSON (--data.keep_file)
#   ACTION_DIR       Optional master-arm action sidecar dir (--data.action_dir)
#   INIT_CKPT        Optional DCP checkpoint for warm-start continuation (--train.init_checkpoint_path)
#   VENV_DIR         Isolated Python venv directory (default: <repo>/.venv if present)
#   NPROC_PER_NODE   Number of GPUs (default: auto-detected via CUDA_VISIBLE_DEVICES / nvidia-smi)
#   MASTER_PORT      DDP rendezvous port (default: random in 29000..30999)
#   PRUNE_CKPTS      Set to 1 to run prune_ckpts.py in the background (default: 0)
#   KEEP_STEPS       Space-separated milestone steps to retain if PRUNE_CKPTS=1 (default: "10000 20000")
#   NEWEST_CKPTS     Number of newest checkpoints kept if PRUNE_CKPTS=1 (default: 2)
#   EXTRA_ARGS       Additional CLI arguments passed to train_lingbotvla.py
set -euo pipefail

: "${TASK:?Set TASK name}"
: "${MODEL_PATH:?Set MODEL_PATH to lingbot-vla-4b directory}"
: "${TOKENIZER_PATH:?Set TOKENIZER_PATH to Qwen2.5-VL-3B-Instruct directory}"
: "${DATA_DIR:?Set DATA_DIR to converted task dataset directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR for checkpoints and logs}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG="${CONFIG:-configs/vla/x2robot_lt.yaml}"
NORM_STATS_FILE="${NORM_STATS_FILE:-$DATA_DIR/norm_stats.json}"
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
  --data.data_name "x2robot_$TASK"
  --data.train_path "$DATA_DIR/train"
  --data.norm_stats_file "$NORM_STATS_FILE"
  --train.output_dir "$OUTPUT_DIR"
)
if [ -n "${TOUCH_BUNDLE:-}" ]; then
  ARGS+=(--train.lingbot_touch.bundle "$TOUCH_BUNDLE")
fi
if [ -n "${KEEP_FILE:-}" ]; then
  ARGS+=(--data.keep_file "$KEEP_FILE")
fi
if [ -n "${ACTION_DIR:-}" ]; then
  ARGS+=(--data.action_dir "$ACTION_DIR")
fi
if [ -n "${INIT_CKPT:-}" ]; then
  ARGS+=(--train.init_checkpoint_path "$INIT_CKPT")
fi
if [ -n "${EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  ARGS+=($EXTRA_ARGS)
fi

PRUNER=""
if [ "${PRUNE_CKPTS:-0}" = "1" ]; then
  KEEP_STEPS="${KEEP_STEPS:-10000 20000}"
  NEWEST_CKPTS="${NEWEST_CKPTS:-2}"
  # shellcheck disable=SC2086
  python experiment/univtac/prune_ckpts.py     --ckpt-dir "$OUTPUT_DIR/checkpoints"     --world "$NPROC_PER_NODE"     --keep $KEEP_STEPS     --newest "$NEWEST_CKPTS"     --interval 300 &
  PRUNER=$!
  trap 'kill "$PRUNER" 2>/dev/null || true' EXIT TERM
fi

python -m torch.distributed.run   --nnodes="${NNODES:-1}"   --nproc-per-node="$NPROC_PER_NODE"   --node-rank="${NODE_RANK:-0}"   --master-addr="${MASTER_ADDR:-127.0.0.1}"   --master-port="$MASTER_PORT"   "${ARGS[@]}"
