#!/usr/bin/env python3
"""Build static-frame-filter index (keep_train.json) for a converted x2robot dataset.

Usage:
    python experiment/x2robot/build_static_keep.py \
        --data-root /path/to/x2robot_prepared \
        --task plug \
        --filter-file /path/to/static_filter/plug.json \
        [--out-dir /path/to/x2robot_prepared/plug/static_v1]

Reads per-episode ``keep_indices`` from ``--filter-file`` and writes ``keep_train.json``
and ``norm_stats_filtered.json`` aligned with the converted HDF5 episode filenames.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_x2robot import stats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="Root directory containing converted <task>/ datasets.")
    ap.add_argument("--task", required=True, help="Task name.")
    ap.add_argument("--filter-file", required=True, help="JSON containing static-frame filter episodes.")
    ap.add_argument("--out-dir", default=None, help="Output directory (default: <data-root>/<task>/static_v1).")
    args = ap.parse_args()

    task_dir = os.path.join(args.data_root, args.task)
    out_dir = args.out_dir or os.path.join(task_dir, "static_v1")

    with open(args.filter_file) as f:
        filt_raw = json.load(f)["episodes"]
    filt = {e["episode_dir"].rstrip("/"): e for e in filt_raw if e.get("split", "train") == "train"}

    with open(os.path.join(task_dir, "train", "index.json")) as f:
        eps = json.load(f)["episodes"]

    keep, S, A, n0 = {}, [], [], 0
    for e in eps:
        entry = filt[e["source"].rstrip("/")]
        k = np.asarray(entry["keep_indices"], dtype=np.int64)
        assert entry["T"] == e["frames"] and k[0] == 0 and k[-1] == e["frames"] - 1
        assert np.all(np.diff(k) > 0)
        keep[e["file"]] = k.tolist()
        n0 += e["frames"]
        with h5py.File(os.path.join(task_dir, "train", e["file"]), "r") as f:
            s, g = f["state"][()][k], f["grip_cmd"][()][k]
        S.append(s)
        act = s.copy()
        act[:, [6, 13]] = g
        A.append(act[np.minimum(np.arange(len(s)) + 1, len(s) - 1)])

    os.makedirs(out_dir, exist_ok=True)
    n1 = sum(len(v) for v in keep.values())
    with open(os.path.join(out_dir, "keep_train.json"), "w") as f:
        json.dump(
            {"task": args.task, "source": os.path.abspath(args.filter_file), "frames": n1, "frames_full": n0, "keep": keep},
            f,
        )
    st = {"observation.state": stats(np.concatenate(S)), "action": stats(np.concatenate(A))}
    with open(os.path.join(out_dir, "norm_stats_filtered.json"), "w") as f:
        json.dump({"norm_stats": st}, f, indent=1)

    print(f"{args.task}: kept {n1}/{n0} frames ({1 - n1 / n0:.1%} dropped) -> {out_dir}")


if __name__ == "__main__":
    main()
