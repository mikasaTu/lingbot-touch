"""Xense fingertip force field -> LingBot-Touch taxel rows (the real-sensor counterpart of ``lingbot_taxels.py``).

LingBot-Touch reads a visuotactile pad as one scalar (normal) deformation at 200 fixed taxels per finger, sampled
from a 240x240 map whose rows run across the finger and whose columns run from the fingertip (column 0) to the
base, seen from outside the pad. The Xense SDK gives the normal force of a 35x20 node grid (``xense.npz``
``<sensor>__force[..., 2]``, newton per node, negative = pressed). Its rows run from the fingertip (row 0) to the
base; its columns are mirrored against the camera (rectify) image, checked on contact frames against the depth
video. UniVTAC feeds the mirrored camera image with the tip at column 0, so here the map is the transposed camera image =
``(-fz[:, ::-1]).T`` resized to 240x240, the same for both pads. ``<arm>_left`` takes the thumb slot, ``<arm>_right``
the index slot; each arm is one hand of the encoder.

A policy input is the ``frames`` rows ending at the current step, left-padded with the first row, divided by the
fixed range ``scale`` and clipped to [0, 1].
"""

from __future__ import annotations

import os

import cv2
import numpy as np

SENSORS = ("left_arm_left", "left_arm_right", "right_arm_left", "right_arm_right")
GRID = (35, 20)
MAP_SIZE = 240
SAMPLING_ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "lingbot_vt240_200_thumb_index.npz")
_OPERATOR = None


def _operator():
    """[2, 200, 700]: the linear map grid node forces -> taxels, for the thumb and the index slot."""
    global _OPERATOR
    if _OPERATOR is None:
        with np.load(SAMPLING_ASSET) as asset:
            indices, weights = asset["indices"].astype(np.int64), asset["weights"].astype(np.float32)
        op = np.empty((2, 200, GRID[0] * GRID[1]), np.float32)
        for k in range(op.shape[2]):
            basis = np.zeros(GRID, np.float32)
            basis.reshape(-1)[k] = 1.0
            m = cv2.resize(np.ascontiguousarray(basis[:, ::-1].T), (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_LINEAR)
            op[:, :, k] = (m.reshape(-1)[indices] * weights).sum(-1)
        _OPERATOR = op
    return _OPERATOR


def force_to_taxels(fz: np.ndarray, slot: int) -> np.ndarray:
    """``fz [N, 35, 20]`` (newton per node, negative = pressed) -> ``[N, 200]`` pressing force at the slot's taxels."""
    return np.clip(-fz.reshape(len(fz), -1).astype(np.float32), 0.0, None) @ _operator()[slot].T


def taxel_window(rows: np.ndarray, t: int, frames: int, scale: float) -> np.ndarray:
    """``rows[F, P, 200]`` -> the ``frames`` rows ending at ``t``, normalized, float32."""
    idx = np.clip(np.arange(t - frames + 1, t + 1), 0, None)
    return np.clip(rows[idx].astype(np.float32) / np.float32(scale), 0.0, 1.0)
