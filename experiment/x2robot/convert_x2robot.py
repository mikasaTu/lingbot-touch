#!/usr/bin/env python3
"""Convert raw dual-arm + Xense tactile episodes into the LingBot-VLA + LingBot-Touch HDF5 layout.

Usage:
    python experiment/x2robot/convert_x2robot.py \
        --task plug \
        --train-list /path/to/plug_train.txt \
        [--heldout-list /path/to/plug_heldout.txt] \
        --out /path/to/x2robot_prepared \
        [--instruction "Optional fixed task instruction"] \
        [--workers 8]

Each line in --train-list / --heldout-list is a path to one raw episode directory containing:
  <name>.npy & <name>.npy.meta.json  Joint states & gripper controller columns
  <name>.json                        Frame timestamps (ns)
  faceImg.mp4, leftImg.mp4, rightImg.mp4  RGB videos synchronized to rows
  instruction.json                   Task prompt mapping (unless --instruction is passed)
  xense.npz                          Optional Xense 35x20 tactile force grids

Outputs under <out>/<task>/:
  {train,heldout}/<episode>.h5:
    face, left, right    JPEG q95 camera frames resized to 224x224
    state     [N, 14]    [follow_left_joint_pos (7), follow_right_joint_pos (7)]
    grip_cmd  [N, 2]     [left_gripper_controller, right_gripper_controller]
    taxels    [N, 4, 200] float16 normal force (N) at LingBot-Touch taxels (if xense.npz exists),
                         ordered (left_arm_left, left_arm_right, right_arm_left, right_arm_right)
  {train,heldout}/index.json
  norm_stats.json        q01/q99 bounds normalization stats over training frames
Finished episodes are skipped automatically on reruns.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
import cv2
import h5py
import numpy as np
import torch
from torchvision.transforms.v2 import Resize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "lingbotvla", "data", "vla_data"))
from xense_taxels import SENSORS, force_to_taxels  # noqa: E402

CAMERAS = {"face": "faceImg.mp4", "left": "leftImg.mp4", "right": "rightImg.mp4"}
IMG = 224
MIN_RANGE = 0.1  # dimensions with q99 - q01 < MIN_RANGE are pinned to midpoint +/- 0.5


def convert(job):
    path, out, prompt = job
    if os.path.isfile(out):
        return
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    name = os.path.basename(path.rstrip("/"))
    with open(f"{path}/{name}.npy.meta.json") as f:
        meta = json.load(f)
    rows = np.load(f"{path}/{name}.npy")
    col = {c["raw_key"]: rows[:, c["start"] : c["end"]] for c in meta["columns"]}
    n = len(rows)
    state = np.concatenate([col["follow_left_joint_pos"], col["follow_right_joint_pos"]], 1)
    grip_cmd = np.concatenate([col["left_gripper_controller"], col["right_gripper_controller"]], 1)
    with open(f"{path}/{name}.json") as f:
        ts = np.array([item["timestamp"] for item in json.load(f)["data"]], dtype=np.int64)
    taxels, gap = None, 0
    if os.path.isfile(f"{path}/xense.npz"):
        taxels = np.empty((n, 4, 200), np.float16)
        with np.load(f"{path}/xense.npz") as z:
            for i, s in enumerate(SENSORS):
                t = z[f"{s}__force_timestamp_ns"]
                k = np.clip(np.searchsorted(t, ts), 1, len(t) - 1)
                k -= (ts - t[k - 1]) < (t[k] - ts)
                gap = max(gap, int(np.abs(t[k] - ts).max()))
                taxels[:, i] = force_to_taxels(z[f"{s}__force"][..., 2], i % 2)[k]
    if len(ts) != n:
        raise ValueError(f"{path}: {len(ts)} json rows, {n} npy rows")
    inst_path = f"{path}/instruction.json"
    platform_inst = json.load(open(inst_path))[name] if os.path.isfile(inst_path) else None
    if prompt:
        instruction = {"instruction_augmented": prompt, "platform": platform_inst}
    elif platform_inst is not None:
        instruction = platform_inst
    else:
        raise ValueError(f"{path}: missing instruction.json and no --instruction override given")

    resize = Resize((IMG, IMG))
    tmp = out + f".tmp{os.getpid()}"
    with h5py.File(tmp, "w") as f:
        f["state"], f["grip_cmd"] = state, grip_cmd
        if taxels is not None:
            f["taxels"] = taxels
        f.attrs.update(source=path, max_tactile_gap_ms=gap / 1e6, instruction=json.dumps(instruction))
        for cam, file in CAMERAS.items():
            d = f.create_dataset(cam, (n,), dtype=h5py.vlen_dtype(np.uint8))
            cap = cv2.VideoCapture(f"{path}/{file}")
            for i in range(n):
                ok, im = cap.read()
                if not ok:
                    raise ValueError(f"{path}/{file}: {i} frames, {n} rows")
                im = resize(torch.from_numpy(im).permute(2, 0, 1)).permute(1, 2, 0).contiguous().numpy()
                d[i] = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].ravel()
            if cap.grab():
                raise ValueError(f"{path}/{file}: more than {n} frames")
            cap.release()
    os.rename(tmp, out)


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


def _read_list(path: str) -> list[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="Task name (output written under <out>/<task>).")
    ap.add_argument("--train-list", required=True, help="Text file listing raw training episode directories.")
    ap.add_argument("--heldout-list", default=None, help="Optional text file listing heldout episode directories.")
    ap.add_argument("--out", required=True, help="Output dataset root directory.")
    ap.add_argument("--instruction", default=None, help="Optional fixed instruction string overriding instruction.json.")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    root = os.path.join(a.out, a.task)
    splits = {"train": a.train_list}
    if a.heldout_list:
        splits["heldout"] = a.heldout_list

    jobs = {}
    for split, list_path in splits.items():
        os.makedirs(os.path.join(root, split), exist_ok=True)
        eps = _read_list(list_path)
        jobs[split] = [
            (p, os.path.join(root, split, f"{os.path.basename(p.rstrip('/'))}.h5"), a.instruction) for p in eps
        ]

    todo = [j for s in jobs for j in jobs[s]]
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(convert, todo)):
            if (i + 1) % 20 == 0:
                print(f"{a.task} {i + 1}/{len(todo)}", flush=True)

    for split in jobs:
        eps, S, A = [], [], []
        for _, p, _ in jobs[split]:
            with h5py.File(p, "r") as f:
                s, g = f["state"][()], f["grip_cmd"][()]
                inst_obj = json.loads(f.attrs["instruction"])
                inst_text = inst_obj["instruction_augmented"] if isinstance(inst_obj, dict) else str(inst_obj)
                eps.append(
                    {
                        "file": os.path.basename(p),
                        "source": str(f.attrs["source"]),
                        "frames": len(s),
                        "instruction": inst_text,
                        "max_tactile_gap_ms": float(f.attrs["max_tactile_gap_ms"]),
                    }
                )
            S.append(s)
            act = s.copy()
            act[:, [6, 13]] = g
            A.append(act[np.minimum(np.arange(len(s)) + 1, len(s) - 1)])
        with open(os.path.join(root, split, "index.json"), "w") as f:
            json.dump({"task": a.task, "frames": sum(e["frames"] for e in eps), "episodes": eps}, f, indent=1)
        print(
            a.task,
            split,
            len(eps),
            "episodes",
            sum(e["frames"] for e in eps),
            "frames",
            "max tactile gap ms",
            max((e["max_tactile_gap_ms"] for e in eps), default=0.0),
        )
        if split == "train":
            st = {"observation.state": stats(np.concatenate(S)), "action": stats(np.concatenate(A))}
            with open(os.path.join(root, "norm_stats.json"), "w") as f:
                json.dump({"norm_stats": st}, f, indent=1)
            for k, v in st.items():
                print(k, "range", np.round(np.subtract(v["q99"], v["q01"]), 3).tolist(), "constant", v["constant_dims"])
    print("DONE-CONVERT", a.task)


if __name__ == "__main__":
    main()
