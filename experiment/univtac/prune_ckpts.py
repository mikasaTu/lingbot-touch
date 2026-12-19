#!/usr/bin/env python3
"""Bound the DCP checkpoints of one run (each is ~50 GB: fp32 model + Adam moments).

Keeps the newest --newest (default two) complete checkpoints and the milestone steps; deletes other complete or abandoned
ones older than the newest complete checkpoint. A checkpoint is complete when model/.metadata,
optimizer/.metadata and one extra_state_rank_*.pt per rank exist. Anything newer than the newest complete
checkpoint (a save in progress) is never touched.
    prune_ckpts.py --ckpt-dir <out>/checkpoints --world 8 --keep 10000 20096 [--interval 300]
"""
import argparse
import glob
import os
import re
import shutil
import time


def complete(d, world):
    return (os.path.isfile(os.path.join(d, "model", ".metadata"))
            and os.path.isfile(os.path.join(d, "optimizer", ".metadata"))
            and len(glob.glob(os.path.join(d, "extra_state", "extra_state_rank_*.pt"))) >= world)


def prune_once(ckpt_dir, world, milestones, newest=2):
    steps = {}
    for d in glob.glob(os.path.join(ckpt_dir, "global_step_*")):
        m = re.fullmatch(r"global_step_(\d+)", os.path.basename(d))
        if m and os.path.isdir(d):
            steps[int(m.group(1))] = d
    done = sorted(s for s, d in steps.items() if complete(d, world))
    if not done:
        return
    keep = set(done[-newest:]) | set(milestones)
    for s in sorted(steps):
        if s < done[-1] and s not in keep:
            print(f"[prune] removing {steps[s]}", flush=True)
            shutil.rmtree(steps[s], ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--keep", type=int, nargs="*", default=[])
    ap.add_argument("--interval", type=int, default=0)
    ap.add_argument("--newest", type=int, default=2)
    a = ap.parse_args()
    while True:
        prune_once(a.ckpt_dir, a.world, a.keep, a.newest)
        if not a.interval:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
