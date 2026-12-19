"""x2robot dual-arm demos (one task) for LingBot-VLA post-training, read the way ``RobotwinDataset`` reads RoboTwin.

``experiment/x2robot/convert_x2robot.py`` writes one h5 per episode plus ``index.json``; see its docstring.

- ``observation.state`` [14] = follower at frame t: [left 6 joints, left gripper, right 6 joints, right gripper],
  the RoboTwin layout.
- ``action`` [50, 14]: arm joints = follower joints of the next frame (t+1 ... t+50, held at the last frame);
  gripper dims 6 and 13 = the gripper position COMMAND of the same next frame (0 = closed), not the follower,
  because a closed command against a held object is what makes the grip force.
- base_0_rgb = head camera, left_wrist_0_rgb / right_wrist_0_rgb = the two wrist cameras, all 224x224.
- ``tactile_taxels`` [16, P, 200]: the rows ending at t of the pads in ``lingbot_touch.pads`` (indices into the stored
  order left_arm_left, left_arm_right, right_arm_left, right_arm_right; default all four), minus the episode's first
  row (zero offset, as the encoder's input guide asks; the episodes start with open, empty grippers), / scale_n,
  clipped to [0, 1]. Right gripper only = pads [2, 3] (thumb slot = right_arm_left, index slot = right_arm_right).
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict

import cv2
import h5py
import numpy as np
import torch
from torchvision.transforms.v2 import Resize

from .transform import Normalizer
from .univtac_dataset import UnivtacDataset, load_norm_stats
from .transform import prepare_action, prepare_images, prepare_language, prepare_state
from .xense_taxels import taxel_window

VIEWS = {"base_0_rgb": "face", "left_wrist_0_rgb": "left", "right_wrist_0_rgb": "right"}
GRIPPER_DIMS = [6, 13]


def decode_jpeg(buf) -> torch.Tensor:
    """JPEG bytes -> float [0, 1] RGB CHW (these files are ordinary JPEGs, so cv2 decodes them to BGR)."""
    img = cv2.cvtColor(cv2.imdecode(np.asarray(buf, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0


class X2robotDataset(UnivtacDataset):
    """Shares ``__len__``, the h5 handle cache, and the filesystem-read retry of ``UnivtacDataset``."""

    def __init__(self, repo_id, config, tokenizer, data_config, image_processor=None, use_depth_align=False):
        if use_depth_align:
            raise ValueError("X2robotDataset has no depth-alignment path")
        self.root = repo_id
        self.config = config
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        with open(os.path.join(repo_id, "index.json")) as f:
            self.episodes = json.load(f)["episodes"]
        self.keep_file = getattr(data_config, "keep_file", None)
        if self.keep_file:  # static-frame removal: an episode = its kept rows, renumbered 0..n-1
            with open(self.keep_file) as f:
                keep = json.load(f)["keep"]
            self.rows = [np.asarray(keep[e["file"]], dtype=np.int64) for e in self.episodes]
        else:
            self.rows = [np.arange(e["frames"]) for e in self.episodes]
        frames = np.array([len(r) for r in self.rows])
        self.frame_ep = np.repeat(np.arange(len(self.episodes)), frames)
        self.frame_t = np.concatenate([np.arange(n) for n in frames])
        self.action_dir = getattr(data_config, "action_dir", None)
        self.chunk = int(getattr(data_config, "chunk_size", 50))
        self.resize = Resize((data_config.img_size, data_config.img_size))
        self.normalizer = Normalizer(
            norm_stats=load_norm_stats(data_config.norm_stats_file),
            from_file=True,
            data_type="customized",
            norm_type={"observation.state": data_config.norm_type, "action": data_config.norm_type},
        )
        self.lt = dict(getattr(config, "lingbot_touch", None) or {})
        self._h5 = OrderedDict()
        self._pid = None

    def raw_item(self, idx):
        """Un-normalized sample: state [14], action chunk [50, 14], is_pad [50], images, taxel window."""
        t = int(self.frame_t[idx])
        e = int(self.frame_ep[idx])
        ep, rows = self.episodes[e], self.rows[e]
        n = len(rows)
        f = self._file(os.path.join(self.root, ep["file"]))
        state = f["state"][()][rows]
        steps = np.arange(t, t + self.chunk)
        nxt = np.minimum(steps + 1, n - 1)
        if self.action_dir:  # master arm: all 14 dims from the sidecar, same rows and same kept-row t+1 indexing
            src = np.load(os.path.join(self.action_dir, ep["file"] + ".npy"), mmap_mode="r")
            action = np.asarray(src[rows[nxt]], dtype=np.float32)
        else:
            action = state[nxt]
            action[:, GRIPPER_DIMS] = f["grip_cmd"][()][rows][nxt]
        item = {
            "observation.state": torch.from_numpy(state[t].copy()).float(),
            "action": torch.from_numpy(action).float(),
            "action_is_pad": torch.from_numpy(steps > n - 1),
            "task": ep["instruction"],
        }
        for view, cam in VIEWS.items():
            item[view] = self.resize(decode_jpeg(f[cam][rows[t]]))
        if self.lt:
            frames = int(self.lt.get("frames", 16))
            a = max(0, t - frames + 1)
            pads = list(self.lt.get("pads", [0, 1, 2, 3]))
            win = f["taxels"][rows[a:t + 1]][:, pads].astype(np.float32) - f["taxels"][0][pads].astype(np.float32)
            item["tactile_taxels"] = torch.from_numpy(taxel_window(win, t - a, frames, float(self.lt["scale_n"])))
        return item

    def getdata(self, idx):
        item = self.raw_item(idx)
        normalized = self.normalizer.normalize(item)
        batch_dict = {
            "image": {view: (item[view] * 255).to(torch.uint8) for view in VIEWS},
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
