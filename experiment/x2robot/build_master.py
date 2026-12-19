#!/usr/bin/env python3
"""Build master-arm action sidecars for converted x2robot datasets without modifying HDF5 files.

Usage:
    python experiment/x2robot/build_master.py \
        --data-root /path/to/x2robot_prepared \
        --task plug \
        [--keep-file /path/to/x2robot_prepared/plug/static_v1/keep_train.json]

Writes:
  <data-root>/<task>/master_v1/<split>/<episode>.h5.npy  float32 [N, 14]:
    [master_left_joint_pos[:6], master_left_gripper, master_right_joint_pos[:6], master_right_gripper]
  <data-root>/<task>/master_v1/norm_stats_master.json:
    observation.state copied from <task>/norm_stats.json (follower state),
    action computed from master-arm targets over kept training rows (t+1 indexing).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

MIN_RANGE = 0.1


def stats(x):
    q01, q99 = np.quantile(x.astype(np.float64), [0.01, 0.99], axis=0)
    const = (q99 - q01) < MIN_RANGE
    mid = (q01 + q99) / 2
    q01, q99 = np.where(const, mid - 0.5, q01), np.where(const, mid + 0.5, q99)
    return {
        "q01": q01.tolist(),
        "q99": q99.tolist(),
        "min": x.min(0).tolist(),
        "max": x.max(0).tolist(),
        "mean": x.mean(0).tolist(),
        "std": x.std(0).tolist(),
        "constant_dims": np.flatnonzero(const).tolist(),
    }


def extract_master(source: str, frames: int) -> np.ndarray:
    name = os.path.basename(source.rstrip("/"))
    with open(f"{source}/{name}.npy.meta.json") as f:
        meta = json.load(f)
    rows = np.load(f"{source}/{name}.npy", mmap_mode="r")
    c = {x["raw_key"]: (x["start"], x["end"]) for x in meta["columns"]}
    get = lambda k: np.asarray(rows[:, slice(*c[k])], dtype=np.float32)
    for k in ("master_left_joint_pos", "master_right_joint_pos"):
        assert c[k][1] - c[k][0] == 7, (source, k, c[k])
    a = np.concatenate(
        [
            get("master_left_joint_pos")[:, :6],
            get("master_left_gripper"),
            get("master_right_joint_pos")[:, :6],
            get("master_right_gripper"),
        ],
        axis=1,
    )
    assert a.shape == (frames, 14), (source, a.shape, frames)
    assert np.isfinite(a).all(), source
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="Root directory containing converted <task>/ datasets.")
    ap.add_argument("--task", required=True, help="Task name.")
    ap.add_argument("--keep-file", default=None, help="Optional static-frame filter JSON (keep_train.json).")
    ap.add_argument("--out-dir", default=None, help="Optional output directory (default: <data-root>/<task>/master_v1).")
    args = ap.parse_args()

    task_dir = os.path.join(args.data_root, args.task)
    out = args.out_dir or os.path.join(task_dir, "master_v1")
    keep = None
    if args.keep_file:
        with open(args.keep_file) as f:
            keep = json.load(f)["keep"]

    A = []
    for split in ("heldout", "train"):
        idx_path = os.path.join(task_dir, split, "index.json")
        if not os.path.isfile(idx_path):
            continue
        os.makedirs(os.path.join(out, split), exist_ok=True)
        with open(idx_path) as f:
            eps = json.load(f)["episodes"]
        for i, e in enumerate(eps):
            p = os.path.join(out, split, f"{e['file']}.npy")
            if os.path.isfile(p):
                a = np.load(p)
            else:
                a = extract_master(e["source"], e["frames"])
                tmp = p + ".tmp.npy"
                np.save(tmp, a)
                os.rename(tmp, p)
            if split == "train":
                r = np.asarray(keep[e["file"]], dtype=np.int64) if keep is not None else np.arange(e["frames"])
                A.append(a[r][np.minimum(np.arange(len(r)) + 1, len(r) - 1)])
            if (i + 1) % 100 == 0:
                print(args.task, split, i + 1, len(eps), flush=True)

    with open(os.path.join(task_dir, "norm_stats.json")) as f:
        old = json.load(f)["norm_stats"]
    st = {"observation.state": old["observation.state"], "action": stats(np.concatenate(A))}
    with open(os.path.join(out, "norm_stats_master.json"), "w") as f:
        json.dump({"norm_stats": st}, f, indent=1)
    print(args.task, "action rows", sum(len(a) for a in A), "constant", st["action"]["constant_dims"])
    print("DONE-MASTER", args.task)


if __name__ == "__main__":
    main()
