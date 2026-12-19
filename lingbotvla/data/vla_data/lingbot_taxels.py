"""UniVTAC gel depth -> LingBot-Touch taxel rows.

LingBot-Touch reads visuotactile sensors as scalar deformation at virtual taxels: pretraining aggregates
each finger's 240x240 deformation map onto 200 fixed taxels with fixed weights (official layout
``visuotactile_deformation240_canonical_right_v1``, stored here as ``assets/lingbot_vt240_200_thumb_index.npz``).
UniVTAC's gel pads give the internal camera's depth in mm and the gel surface sits at 28.3 mm, so the
deformation is ``28.3 - depth`` clipped at zero. The left pad takes the thumb slot (columns flipped), the
right pad the index slot (rows flipped), the 240x320 map is squashed to 240x240.

A policy input is the ``frames`` rows ending at the current step, left-padded with the first row, divided
by the fixed range ``scale_mm`` and clipped to [0, 1].
"""

from __future__ import annotations

import os

import cv2
import numpy as np

GEL_SURFACE_MM = 28.3  # UniVTAC gsmini camera_to_surface 0.0283 m; depth clips at 34 mm
MAP_SIZE = 240
SAMPLING_ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "lingbot_vt240_200_thumb_index.npz")
_SAMPLING = None


def _sampling():
    global _SAMPLING
    if _SAMPLING is None:
        with np.load(SAMPLING_ASSET) as asset:
            _SAMPLING = (asset["indices"].astype(np.int64), asset["weights"].astype(np.float32))
    return _SAMPLING


def depth_to_taxels(depth_left: np.ndarray, depth_right: np.ndarray, gel_surface_mm: float = GEL_SURFACE_MM) -> np.ndarray:
    """Gel depth maps (mm, ``[240, 320]`` each) -> deformation at the thumb and index taxels, ``[2, 200]`` mm."""
    indices, weights = _sampling()
    out = np.empty(indices.shape[:2], dtype=np.float32)
    for slot, (depth, flip_axis) in enumerate(((depth_left, 1), (depth_right, 0))):
        deformation = np.clip(np.float32(gel_surface_mm) - np.asarray(depth, dtype=np.float32), 0.0, None)
        deformation = np.ascontiguousarray(np.flip(deformation, axis=flip_axis))
        deformation = cv2.resize(deformation, (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_AREA)
        out[slot] = (deformation.reshape(-1)[indices[slot]] * weights[slot]).sum(axis=-1)
    return out


def taxel_window(rows: np.ndarray, t: int, frames: int, scale_mm: float) -> np.ndarray:
    """``rows[F, 2, 200]`` (mm, float16) -> the ``frames`` rows ending at ``t``, normalized, float32."""
    idx = np.clip(np.arange(t - frames + 1, t + 1), 0, None)
    return np.clip(rows[idx].astype(np.float32) / np.float32(scale_mm), 0.0, 1.0)
