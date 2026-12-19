#!/usr/bin/env python3
"""Build the LingBot-VLA + LingBot-Touch UniVTAC dataset from a selection manifest.

Usage:
    python experiment/univtac/prep_data.py \
        --selection experiment/univtac/selection.json \
        --raw-root /path/to/univtac/raw \
        --out /path/to/univtac_prepared \
        [--workers 12]

For each split (train, heldout) writes <out>/<split>/:
  index.json   episodes [{task, seed, path, frames, offset, prompt, camera_type}]
  joints.npy   [N, 9] float32, embodiment/joint of every frame
  taxels.npy   [N, 2, 200] float16, LingBot-Touch taxel deformation in mm (depth_to_taxels)
and <out>/norm_stats.json (bounds_99: q01/q99 of observation.state = joint[:8] and
action = next frame's joint[:8] over training frames). Per-episode results are cached under
<out>/work so reruns skip completed episodes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "lingbotvla", "data", "vla_data"))
from lingbot_taxels import GEL_SURFACE_MM, depth_to_taxels  # noqa: E402


def build_episode(job):
    path, cache = job
    if os.path.isfile(cache):
        with np.load(cache) as z:
            return z["joints"].shape[0]
    with h5py.File(path, "r") as f:
        joints = f["embodiment/joint"][()].astype(np.float32)
        left = f["tactile/left_tactile/depth"]
        right = f["tactile/right_tactile/depth"]
        if not (len(joints) == len(left) == len(right) == len(f["observation/head/rgb"]) == len(f["observation/wrist/rgb"])):
            raise ValueError(f"{path}: frame counts differ")
        taxels = np.stack([depth_to_taxels(left[i], right[i], GEL_SURFACE_MM) for i in range(len(joints))]).astype(np.float16)
    tmp = cache + ".tmp.npz"
    np.savez(tmp, joints=joints, taxels=taxels)
    os.replace(tmp, cache)
    return len(joints)


def resolve_episode_path(raw_path: str, raw_root: str | None) -> str:
    if os.path.isabs(raw_path):
        return raw_path
    if not raw_root:
        raise ValueError(
            f"Selection entry {raw_path!r} is relative; pass --raw-root (or set UNIVTAC_RAW_ROOT)."
        )
    return os.path.abspath(os.path.join(raw_root, raw_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True, help="Path to selection.json manifest.")
    ap.add_argument(
        "--raw-root",
        default=os.environ.get("UNIVTAC_RAW_ROOT"),
        help="Root directory of raw UniVTAC HDF5 episodes (required when selection.json uses relative paths).",
    )
    ap.add_argument("--out", required=True, help="Output directory for prepared splits and norm_stats.json.")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    with open(args.selection) as f:
        sel = json.load(f)
    raw_root = args.raw_root or sel.get("raw_root") or None

    jobs, meta = [], []
    for split in ("train", "heldout"):
        for task in sorted(sel["tasks"]):
            spec = sel["tasks"][task]
            os.makedirs(os.path.join(args.out, "work", task), exist_ok=True)
            for e in spec.get(split, []):
                ep_path = resolve_episode_path(e["path"], raw_root)
                cache = os.path.join(args.out, "work", task, f"{e['seed']}.npz")
                jobs.append((ep_path, cache))
                meta.append(
                    dict(
                        split=split,
                        task=task,
                        seed=e["seed"],
                        path=ep_path,
                        prompt=spec["prompt"],
                        camera_type=spec["camera_type"],
                        cache=cache,
                        frames_sel=e.get("frames"),
                    )
                )

    with ProcessPoolExecutor(args.workers) as pool:
        for i, n in enumerate(pool.map(build_episode, jobs, chunksize=2)):
            meta[i]["frames"] = n
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)

    bad = [m for m in meta if m["frames_sel"] is not None and m["frames"] != m["frames_sel"]]
    if bad:
        print(
            "WARNING selection frame counts differ:",
            [(m["task"], m["seed"], m["frames"], m["frames_sel"]) for m in bad[:5]],
        )

    for split in ("train", "heldout"):
        eps, joints, taxels, off = [], [], [], 0
        for m in (m for m in meta if m["split"] == split):
            with np.load(m["cache"]) as z:
                joints.append(z["joints"])
                taxels.append(z["taxels"])
            eps.append({k: m[k] for k in ("task", "seed", "path", "frames", "prompt", "camera_type")} | {"offset": off})
            off += m["frames"]
        if not eps:
            continue
        d = os.path.join(args.out, split)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "joints.npy"), np.concatenate(joints))
        np.save(os.path.join(d, "taxels.npy"), np.concatenate(taxels))
        with open(os.path.join(d, "index.json"), "w") as f:
            json.dump({"episodes": eps, "frames": off, "selection": os.path.abspath(args.selection)}, f, indent=1)
        print(split, len(eps), "episodes", off, "frames")

    with open(os.path.join(args.out, "train", "index.json")) as f:
        tr = json.load(f)["episodes"]
    J = np.load(os.path.join(args.out, "train", "joints.npy"))
    state = J[:, :8]
    act = np.concatenate([J[e["offset"] + np.minimum(np.arange(e["frames"]) + 1, e["frames"] - 1), :8] for e in tr])
    stats = {}
    for key, x in (("observation.state", state), ("action", act)):
        q01, q99 = np.quantile(x.astype(np.float64), [0.01, 0.99], axis=0)
        stats[key] = {
            "q01": q01.tolist(),
            "q99": q99.tolist(),
            "min": x.min(0).tolist(),
            "max": x.max(0).tolist(),
            "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(),
        }
        print(key, "q99-q01", np.round(q99 - q01, 4).tolist())
    with open(os.path.join(args.out, "norm_stats.json"), "w") as f:
        json.dump({"norm_stats": stats, "frames": int(len(J))}, f, indent=1)
    print("DONE-PREP")


if __name__ == "__main__":
    main()
