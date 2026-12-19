#!/usr/bin/env python3
"""Convert a DCP training checkpoint to HuggingFace safetensors weights for inference.

Follows train_lingbotvla.py's save_hf_weights path: ckpt_to_state_dict(dcp) ->
save_model_weights(fp32), plus the run's model_assets (config.json and processor files).
Default output: <run_dir>/checkpoints/global_step_<step>/hf_ckpt.

Usage:
    python experiment/univtac/export_hf.py <run_dir> <step> [--output <out_dir>]
"""
import argparse
import os
import shutil
import sys

import torch

from lingbotvla.checkpoint import ckpt_to_state_dict
from lingbotvla.models import save_model_weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="Training output directory containing checkpoints/ and model_assets/.")
    ap.add_argument("step", type=int, help="Checkpoint step number (global_step_<step>).")
    ap.add_argument("--output", default=None, help="Optional export directory (default: <ckpt>/hf_ckpt).")
    args = ap.parse_args()

    ckpt = os.path.join(args.run_dir, "checkpoints", f"global_step_{args.step}")
    out = args.output or os.path.join(ckpt, "hf_ckpt")
    if os.path.isfile(os.path.join(out, "config.json")) and any(
        n.endswith(".safetensors") for n in os.listdir(out)
    ):
        print("exists", out)
        sys.exit(0)

    state_dict = ckpt_to_state_dict(save_checkpoint_path=ckpt, output_dir=args.run_dir, ckpt_manager="dcp")
    touch = sorted(k for k in state_dict if "lingbot_touch" in k)
    print(f"{len(state_dict)} tensors, {len(touch)} LingBot-Touch readout tensors")

    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    save_model_weights(tmp, state_dict, save_dtype=torch.float32)

    assets = os.path.join(args.run_dir, "model_assets")
    if os.path.isdir(assets):
        for name in os.listdir(assets):
            src = os.path.join(assets, name)
            if os.path.isfile(src) and not os.path.exists(os.path.join(tmp, name)):
                shutil.copy2(src, tmp)

    os.replace(tmp, out)
    print("exported", out, sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
