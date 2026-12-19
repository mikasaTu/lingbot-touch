# LingBot-VLA + LingBot-Touch

Integration of the frozen **LingBot-Touch** tactile foundation encoder into **LingBot-VLA** for tactile-conditioned manipulation across both simulation (**UniVTAC**, single-arm gel-depth sensors) and dual-arm real-robot tasks (**X2Robot / Xense** force-field tactile sensors).

## Overview

- **Tactile Conditioning (`lingbotvla/models/vla/pi0/lingbot_touch.py`)**:
  - Uses a frozen **LingBot-Touch-Tiny** encoder (vendored in `third_party/lingbot_touch/`, always evaluated in `fp32` `eval` mode outside FSDP parameter sharding) over a 16-frame tactile taxel window per hand.
  - Trains a lightweight cross-attention readout (`LingBotTouchReadout`, 40 learnable queries per hand, width 192, 3 heads, MLP 768) projected to the action expert width and prepended to the action suffix:
    - Single-hand (`hands: 1`): `[touch (40) | state | actions]`
    - Dual-hand (`hands: 2`): `[touch_left (40) | touch_right (40) | state | actions]`
  - Supports deterministic seeded initialization (`init_seed`, `out_init_rms`) and optional state-token bias initialization (`out_bias_from_state: true`) for stable early-step gradients.
- **No `flash-attn` Required (`LINGBOT_ATTN=sdpa`)**:
  - Joint VLA attention and Qwen2.5-VL vision attention default to exact memory-efficient PyTorch SDPA (`sdpa_attention_forward` and `Qwen2_5_VLVisionVarlenSdpaAttention`), compatible with PyTorch 2.5.1 + `torch.compile` + FSDP2 out of the box. Set `LINGBOT_ATTN=flex` to restore upstream FlexAttention.
- **Data & Training Pipelines**:
  - **UniVTAC (Simulation)**: Gel depth map -> 200 canonical virtual taxels (`lingbot_taxels.py`), `UnivtacDataset`, 8-task manifest (`experiment/univtac/selection.json`), DCP -> HuggingFace export (`export_hf.py`), and process-isolated HTTP inference server (`lingbot_server.py` + `deploy_policy.py`) for Isaac Sim evaluation.
  - **Dual-Arm Real Robot (`x2robot` + Xense)**: 35x20 Xense normal force grid -> 200 virtual taxels (`xense_taxels.py`), `X2robotDataset` with optional static-frame filtering (`--data.keep_file`) and master-arm action sidecars (`--data.action_dir`), supporting dual-hand (`x2robot_lt.yaml`), right-hand-only (`x2robot_rt.yaml` / `x2robot_rt_still.yaml`), and no-touch baseline (`x2robot_nt.yaml`).

---

## Repository Structure

```text
.
├── configs/
│   ├── norm/robotwin_5.yaml
│   └── vla/
│       ├── univtac_lt.yaml            # UniVTAC single-arm + LingBot-Touch
│       ├── x2robot_lt.yaml            # Dual-arm + dual-hand LingBot-Touch
│       ├── x2robot_rt.yaml            # Dual-arm + right-hand LingBot-Touch
│       ├── x2robot_rt_still.yaml      # Static-filtered continuation (right-hand)
│       ├── x2robot_nt.yaml            # Dual-arm baseline without tactile tokens
│       └── robotwin_load20000h*.yaml  # Upstream RoboTwin configs
├── lingbotvla/
│   ├── data/vla_data/
│   │   ├── assets/lingbot_vt240_200_thumb_index.npz
│   │   ├── lingbot_taxels.py          # UniVTAC gel depth -> 200 taxels
│   │   ├── xense_taxels.py            # Xense 35x20 normal force -> 200 taxels
│   │   ├── univtac_dataset.py         # UniVTAC PyTorch Dataset
│   │   └── x2robot_dataset.py         # Dual-arm Xense PyTorch Dataset
│   └── models/vla/pi0/
│       ├── lingbot_touch.py           # Frozen LingBot-Touch encoder + readout
│       ├── modeling_lingbot_vla.py    # Action suffix touch conditioning + SDPA
│       ├── qwenvl_in_vla.py           # Block-diagonal varlen SDPA vision attention
│       └── utils.py                   # Joint SDPA attention kernel
├── tasks/vla/train_lingbotvla.py      # FSDP2 distributed training entry point
├── experiment/
│   ├── univtac/
│   │   ├── prep_data.py               # Raw UniVTAC HDF5 -> training split + norm stats
│   │   ├── selection.json             # 8-task x 100-demo split (relative paths)
│   │   ├── train.sh                   # Portable multi-GPU training launcher
│   │   ├── export_hf.py               # DCP checkpoint -> HF safetensors export
│   │   ├── prune_ckpts.py             # Optional DCP checkpoint disk-quota pruner
│   │   ├── eval_univtac.sh            # Portable UniVTAC closed-loop eval wrapper
│   │   └── policy/lingbotvla_lt/      # Isolated HTTP server + UniVTAC policy adapter
│   └── x2robot/
│       ├── convert_x2robot.py         # Raw dual-arm + Xense episodes -> HDF5 + norm stats
│       ├── build_static_keep.py       # Static-frame-filter index builder
│       ├── build_master.py            # Master-arm action sidecar builder
│       └── train.sh                   # Portable multi-GPU training launcher
├── third_party/lingbot_touch/         # Vendored Robbyant/lingbot-touch (commit c6268dd)
├── scripts/
│   ├── setup_env.sh                   # One-command isolated Python 3.11 venv setup
│   ├── run_isolated.sh                # Run commands cleanly inside the isolated venv
│   └── download_hf_model.py           # HuggingFace snapshot downloader
├── constraints.txt                    # Verified Python 3.11 / PyTorch 2.5.1 pins
├── requirements.txt                   # Runtime Python dependencies
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

---

## Isolated Environment Setup

To avoid conflicts with system packages, Conda environments, Isaac Sim (Python 3.10), or upstream `third_party/lingbot_touch` pins (Python 3.12 / PyTorch 2.11), build a dedicated **Python 3.11 + PyTorch 2.5.1** virtual environment:

```bash
# Creates ./.venv with PYTHONNOUSERSITE=1 and verified constraints (default: CUDA 12.4)
bash scripts/setup_env.sh

# Optional: specify a custom venv path, Python binary, or CUDA variant (cu124 | cu121 | cpu)
bash scripts/setup_env.sh --venv /path/to/lingbot-touch-venv --python python3.11 --cuda cu124
```

### Important Isolation Notes

1. **Do NOT `pip install third_party/lingbot_touch`**: its upstream `pyproject.toml` pins `python>=3.12,<3.13` and `torch==2.11.0`. `lingbotvla/models/vla/pi0/lingbot_touch.py` adds `third_party/lingbot_touch` to `sys.path` automatically at runtime and runs cleanly on PyTorch 2.5.1.
2. **Run commands without host leakage**: use `bash scripts/run_isolated.sh <cmd>` (or export `PYTHONNOUSERSITE=1` after activating `.venv`) so user-level packages under `~/.local` do not interfere.
3. **Dual-environment evaluation (UniVTAC / Isaac Sim)**: `experiment/univtac/policy/lingbotvla_lt/deploy_policy.py` runs inside Isaac Sim's Python environment and spawns `lingbot_server.py` as a clean subprocess inside `LINGBOT_VENV` (stripping `PYTHONHOME`, `LD_PRELOAD`, `LD_LIBRARY_PATH`, `VIRTUAL_ENV`, `CONDA_PREFIX`, `PYTHONPATH`, and enforcing `PYTHONNOUSERSITE=1`).

---

## Pretrained Model Downloads

Download the three required checkpoints to a local directory (e.g. `./models`):

```bash
bash scripts/run_isolated.sh python scripts/download_hf_model.py   --repo_id robbyant/lingbot-vla-4b --local_dir ./models

bash scripts/run_isolated.sh python scripts/download_hf_model.py   --repo_id Qwen/Qwen2.5-VL-3B-Instruct --local_dir ./models

bash scripts/run_isolated.sh python scripts/download_hf_model.py   --repo_id robbyant/lingbot-touch-tiny --local_dir ./models
```

> By default, the configs check `encoder_sha256` against the official `lingbot-touch-tiny/encoder.pt`. Remove or update `encoder_sha256` in the YAML config if using another tactile encoder bundle (e.g. `lingbot-touch-small`).

---

## Workflow 1: UniVTAC (Simulation)

### 1. Prepare Data

```bash
bash scripts/run_isolated.sh python experiment/univtac/prep_data.py   --selection experiment/univtac/selection.json   --raw-root /path/to/univtac/raw   --out /path/to/univtac_prepared   --workers 12
```

### 2. Train (Multi-GPU FSDP2)

```bash
MODEL_PATH=./models/lingbot-vla-4b TOKENIZER_PATH=./models/Qwen2.5-VL-3B-Instruct TOUCH_BUNDLE=./models/lingbot-touch-tiny DATA_DIR=/path/to/univtac_prepared OUTPUT_DIR=./outputs/univtac_lt bash experiment/univtac/train.sh
```

Set `PRUNE_CKPTS=1` to periodically prune older DCP checkpoints while keeping milestone steps (`KEEP_STEPS="10000 20096"`).

### 3. Export DCP Checkpoint to HuggingFace Format

```bash
bash scripts/run_isolated.sh python experiment/univtac/export_hf.py   ./outputs/univtac_lt 20096
```

This creates `./outputs/univtac_lt/checkpoints/global_step_20096/hf_ckpt`.

### 4. Closed-Loop Evaluation (Isolated Server + Isaac Sim)

```bash
UNIVTAC_REPO=/path/to/UniVTAC UNIVTAC_PYTHON=/path/to/univtac_isaac_venv/bin/python LINGBOT_VENV="$PWD/.venv" TASK=insert_tube CHECKPOINT=./outputs/univtac_lt/checkpoints/global_step_20096/hf_ckpt NUM_EPISODES=20 bash experiment/univtac/eval_univtac.sh
```

If evaluating a checkpoint copied from another machine, pass `LINGBOT_TOKENIZER_PATH`, `LINGBOT_NORM_STATS`, and `LINGBOT_TOUCH_BUNDLE` to override the paths recorded in `lingbotvla_cli.yaml`.

---

## Workflow 2: Dual-Arm Real Robot (`x2robot` + Xense)

### 1. Convert Raw Episodes to HDF5 + Normalization Stats

Prepare plain-text episode lists (`train.txt` and optional `heldout.txt`), one raw episode directory per line:

```bash
bash scripts/run_isolated.sh python experiment/x2robot/convert_x2robot.py   --task plug   --train-list /path/to/plug_train.txt   --heldout-list /path/to/plug_heldout.txt   --out /path/to/x2robot_prepared   --workers 8
```

### 2. Optional: Static-Frame Filtering & Master-Arm Action Sidecars

```bash
# Static-frame filter index -> keep_train.json
bash scripts/run_isolated.sh python experiment/x2robot/build_static_keep.py   --data-root /path/to/x2robot_prepared   --task plug   --filter-file /path/to/static_filter/plug.json

# Master-arm action targets -> master_v1/{train,heldout}/*.h5.npy & norm_stats_master.json
bash scripts/run_isolated.sh python experiment/x2robot/build_master.py   --data-root /path/to/x2robot_prepared   --task plug   --keep-file /path/to/x2robot_prepared/plug/static_v1/keep_train.json
```

### 3. Train

Available configs under `configs/vla/`:
- `x2robot_lt.yaml`: dual-hand tactile (`hands: 2`, pads `[0, 1, 2, 3]`)
- `x2robot_rt.yaml`: right-hand tactile only (`hands: 1`, pads `[2, 3]`)
- `x2robot_rt_still.yaml`: static-frame-filtered continuation to 50k steps
- `x2robot_nt.yaml`: vision + proprioception baseline without tactile tokens

```bash
TASK=plug CONFIG=configs/vla/x2robot_lt.yaml MODEL_PATH=./models/lingbot-vla-4b TOKENIZER_PATH=./models/Qwen2.5-VL-3B-Instruct TOUCH_BUNDLE=./models/lingbot-touch-tiny DATA_DIR=/path/to/x2robot_prepared/plug OUTPUT_DIR=./outputs/x2robot_plug_lt bash experiment/x2robot/train.sh
```

For static-filtered master-arm continuation from an existing DCP checkpoint, set `CONFIG=configs/vla/x2robot_rt_still.yaml`, `KEEP_FILE=.../keep_train.json`, `ACTION_DIR=.../master_v1/train`, `NORM_STATS_FILE=.../master_v1/norm_stats_master.json`, and `INIT_CKPT=.../global_step_20000`.

### 4. Export Checkpoint

```bash
bash scripts/run_isolated.sh python experiment/univtac/export_hf.py   ./outputs/x2robot_plug_lt 20000
```

---

## License & Acknowledgments

- Licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).
- Upstream attributions and third-party notices are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`third_party/lingbot_touch/THIRD_PARTY_NOTICES.md`](third_party/lingbot_touch/THIRD_PARTY_NOTICES.md).
