"""UniVTAC demos for LingBot-VLA post-training, read the way ``RobotwinDataset`` reads RoboTwin.

Reads prepared UniVTAC splits (e.g., 8 tasks x 100 demos in ``experiment/univtac/selection.json``).
``experiment/univtac/prep_data.py`` writes, per split:
``index.json`` (episodes: task, seed, raw hdf5 path, frames, offset, prompt, camera_type),
``joints.npy`` [N, 9] (``embodiment/joint`` of every frame) and ``taxels.npy`` [N, 2, 200] float16 mm.
Camera frames are decoded from the raw hdf5 JPEGs on access.

Mapping to the RoboTwin layout of the official recipe:
- ``observation.state`` = joint[:8] at frame t (7 arm joints + 1 finger joint; what the env's
  ``take_action(qpos)`` takes); ``action`` at frame i = joint[:8] at frame i + 1 (held at the last frame),
  chunk = actions t .. t+49, ``action_is_pad`` beyond the episode, as LeRobot's delta timestamps give.
- base_0_rgb = head camera; left_wrist_0_rgb = wrist camera only on UniVTAC ``camera_type: all`` tasks
  (insert_tube, lift_can), missing otherwise; right_wrist_0_rgb missing. Missing views get
  ``img_mask = False`` from ``prepare_images``.
- Images: float [0, 1] -> ``Resize((img_size, img_size))`` -> x255 uint8, exactly the RobotwinDataset path.
- Normalization: ``bounds_99_woclip`` from ``norm_stats_file`` (q01/q99 over the training frames).
- With ``config.lingbot_touch`` set, ``tactile_taxels`` = the 16 taxel rows ending at t, / scale_mm, [0, 1].
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms.v2 import Resize  # same class as RobotwinDataset's image_transforms

from .lingbot_taxels import taxel_window
from .transform import Normalizer, prepare_action, prepare_images, prepare_language, prepare_state

HEAD_KEY = "observation/head/rgb"
WRIST_KEY = "observation/wrist/rgb"


def decode_jpeg(buf) -> torch.Tensor:
    """hdf5 JPEG bytes -> float [0, 1] CHW (cv2 decode of these files is already RGB)."""
    img = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("JPEG decode failed")
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0


def load_norm_stats(path: str) -> dict:
    with open(path) as f:
        return json.load(f)["norm_stats"]


class UnivtacDataset(Dataset):
    def __init__(self, repo_id, config, tokenizer, data_config, image_processor=None, use_depth_align=False):
        if use_depth_align:
            raise ValueError("UnivtacDataset has no depth-alignment path")
        self.root = repo_id
        self.config = config
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        with open(os.path.join(repo_id, "index.json")) as f:
            self.episodes = json.load(f)["episodes"]
        self.joints = np.load(os.path.join(repo_id, "joints.npy"))
        frames = np.array([e["frames"] for e in self.episodes])
        self.frame_ep = np.repeat(np.arange(len(self.episodes)), frames)
        self.frame_t = np.concatenate([np.arange(n) for n in frames])
        if int(frames.sum()) != len(self.joints):
            raise ValueError(f"{repo_id}: index has {frames.sum()} frames, joints.npy {len(self.joints)}")
        self.chunk = int(getattr(data_config, "chunk_size", 50))
        self.resize = Resize((data_config.img_size, data_config.img_size))
        self.normalizer = Normalizer(
            norm_stats=load_norm_stats(data_config.norm_stats_file),
            from_file=True,
            data_type="customized",
            norm_type={"observation.state": data_config.norm_type, "action": data_config.norm_type},
        )
        self.lt = dict(getattr(config, "lingbot_touch", None) or {})
        self.taxels = np.load(os.path.join(repo_id, "taxels.npy"), mmap_mode="r") if self.lt else None
        self._h5 = OrderedDict()
        self._pid = None

    def __len__(self):
        return len(self.frame_ep)

    def _file(self, path):
        if self._pid != os.getpid():  # handles are per worker process
            self._h5, self._pid = OrderedDict(), os.getpid()
        f = self._h5.pop(path, None)
        if f is None:
            f = h5py.File(path, "r")
        self._h5[path] = f
        while len(self._h5) > 16:
            self._h5.popitem(last=False)[1].close()
        return f

    def raw_item(self, idx):
        """Un-normalized sample: state [8], action chunk [50, 8], is_pad [50], images, taxel window."""
        e, t = int(self.frame_ep[idx]), int(self.frame_t[idx])
        ep = self.episodes[e]
        o, n = ep["offset"], ep["frames"]
        steps = np.arange(t, t + self.chunk)
        ep_path = ep["path"] if os.path.isabs(ep["path"]) else os.path.join(self.root, ep["path"])
        f = self._file(ep_path)
        item = {
            "observation.state": torch.from_numpy(self.joints[o + t, :8].copy()),
            "action": torch.from_numpy(self.joints[o + np.minimum(steps + 1, n - 1), :8].copy()),
            "action_is_pad": torch.from_numpy(steps > n - 1),
            "head": self.resize(decode_jpeg(f[HEAD_KEY][t])),
            "task": ep["prompt"],
        }
        if ep["camera_type"] == "all":
            item["wrist"] = self.resize(decode_jpeg(f[WRIST_KEY][t]))
        if self.lt:
            rows = self.taxels[o:o + n]
            item["tactile_taxels"] = torch.from_numpy(
                taxel_window(rows, t, int(self.lt.get("frames", 16)), float(self.lt["scale_mm"])))
        return item

    def getdata(self, idx):
        item = self.raw_item(idx)
        normalized = self.normalizer.normalize(item)
        images = {"base_0_rgb": (item["head"] * 255).to(torch.uint8)}
        if "wrist" in item:
            images["left_wrist_0_rgb"] = (item["wrist"] * 255).to(torch.uint8)
        batch_dict = {
            "image": images,
            "state": normalized["observation.state"].to(torch.float32),
            "action": normalized["action"].to(torch.float32),
            "action_is_pad": item["action_is_pad"],
            "prompt": [item["task"]],
        }
        state = prepare_state(self.config, batch_dict)
        lang_tokens, lang_masks = prepare_language(self.config, self.tokenizer, batch_dict)
        actions = prepare_action(self.config, batch_dict)
        images, img_masks, _ = prepare_images(self.config, self.image_processor, batch_dict)
        out = {
            "images": images,
            "img_masks": img_masks,
            "state": state,
            "lang_tokens": lang_tokens,
            "lang_masks": lang_masks,
            "actions": actions,
            "action_is_pad": batch_dict["action_is_pad"],
        }
        if self.lt:
            out["tactile_taxels"] = item["tactile_taxels"]
        return out

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")
        for attempt in range(3):  # retry transient filesystem read errors; a persistent failure raises
            try:
                return self.getdata(idx)
            except OSError:
                if attempt == 2:
                    raise
                self._h5.clear()
