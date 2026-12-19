"""Frozen LingBot-Touch tokens for LingBot-VLA (arXiv 2611.12806, Sec. 5.1 "Integration").

The paper's policy recipe: a frozen LingBot-Touch-Tiny encoder reads a 16-frame tactile window per
hand; its token features are the four output layers, each layer-normalized and concatenated; a
trainable cross-attention readout turns them into 40 tokens per hand, which are projected linearly
to the policy's conditioning width and enter the policy as an additional conditioning input beside
vision and proprioception. Nothing else about the policy or its training changes.

In LingBot-VLA proprioception is the state token at the head of the action expert's suffix, so the
40 tokens go right before it, the way the codebase's own extra conditioning input (``expert_imgs``)
does: [touch x 40 | state | actions]. The encoder stays outside the module tree: it is no parameter
or buffer, so it is never trained, sharded, cast or checkpointed, and it always runs the official
code in fp32 eval mode. It is built on first use, because the model itself is built under
``init_empty_weights`` (every parameter registered then lands on the meta device). For the same
reason the readout's seeded initial values are written by ``load_model_weights`` from
``readout_init_state_dict``; only the readout is trained.

Dual arm (``hands: 2``): the pads of both hands arrive stacked on the finger axis (``[B, T, hands * F, M]``), the
encoder sees each hand separately, and each hand has its own readout: [touch 40 x left | touch 40 x right | state | actions].
"""

from __future__ import annotations

import hashlib
import os
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PREFIX = "model.lingbot_touch."  # parameter names of the readout inside LingbotVlaPolicy


_REPO_ROOT = Path(__file__).resolve().parents[4]


def _import_lingbot(repo: str):
    """Official LingBot-Touch release code; a relative ``repo`` is resolved against this code tree."""
    import sys

    path = Path(os.path.expanduser(os.path.expandvars(str(repo))))
    if not path.is_absolute():
        path = _REPO_ROOT / path
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from data_interfaces.sampling import load_reference_geometry
    from tactile_jepa_inference import load_encoder
    from tactile_jepa_inference.config import EncoderConfig

    return load_reference_geometry, load_encoder, EncoderConfig


def _trunc_normal(shape, std, generator):
    return torch.randn(shape, generator=generator).clamp_(-2.0, 2.0) * std


class _FrozenEncoder:
    """LingBot-Touch target encoder plus the reference taxel geometry, moved to the input's device on use."""

    def __init__(self, repo: str, bundle: str, encoder_sha256: str | None, fingers, num_points: int):
        load_reference_geometry, load_encoder, _ = _import_lingbot(repo)
        bundle_path = str(Path(os.path.expanduser(os.path.expandvars(str(bundle)))))
        if encoder_sha256:
            digest = hashlib.sha256(Path(bundle_path, "encoder.pt").read_bytes()).hexdigest()
            if digest != encoder_sha256:
                raise ValueError(f"{bundle_path}/encoder.pt sha256 {digest} != {encoder_sha256}")
        self.encoder = load_encoder(bundle_path, device="cpu")
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        reference = load_reference_geometry("visuotactile", num_points)
        self.pos_xyz = reference["pos_xyz"]
        self.coverage = torch.zeros_like(reference["coverage_mask"])
        self.coverage[fingers] = reference["coverage_mask"][fingers]
        self.fingers = torch.tensor(fingers, dtype=torch.long)
        self.device = torch.device("cpu")

    def to(self, device: torch.device) -> None:
        if device != self.device:
            self.encoder.to(device)
            self.pos_xyz = self.pos_xyz.to(device)
            self.coverage = self.coverage.to(device)
            self.fingers = self.fingers.to(device)
            self.device = device

    @torch.no_grad()
    def __call__(self, taxels: torch.Tensor) -> torch.Tensor:
        """``[B, T, F, M]`` normalized deformation -> ``[B, T/tubelet * F * M, C]`` token features."""
        self.to(taxels.device)
        batch, frames, _, points = taxels.shape
        signal = torch.zeros(batch, frames, 5, points, 3, dtype=torch.float32, device=taxels.device)
        # Scalar visuotactile sensing lives in the third channel, the first two stay zero.
        signal[:, :, self.fingers, :, 2] = taxels.float()
        with torch.autocast(device_type=taxels.device.type, enabled=False):
            tokens, address = self.encoder.tokenizer(signal, self.pos_xyz, self.coverage, "visuotactile")
            if self.encoder.shared_projector is not None:
                tokens = self.encoder.shared_projector(tokens)
            return self.encoder.transformer(tokens, address)


class LingBotTouchReadout(nn.Module):
    """Learnable queries, one cross-attention block (V-JEPA attentive-pooler layout), then a linear
    map to the policy width. The paper's sizes: 40 queries, width 192, 3 heads, MLP 768."""

    def __init__(self, in_dim, width, heads, mlp_hidden, num_queries, out_dim):
        super().__init__()
        if width % heads:
            raise ValueError("readout width must be divisible by the number of heads")
        self.heads = heads
        self.query_tokens = nn.Parameter(torch.zeros(num_queries, width))
        self.norm1 = nn.LayerNorm(in_dim, eps=1e-6)
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(in_dim, 2 * width)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, mlp_hidden), nn.GELU(), nn.Linear(mlp_hidden, width))
        self.norm_out = nn.LayerNorm(width, eps=1e-6)
        self.out = nn.Linear(width, out_dim)

    @torch.no_grad()
    def seeded_init_(self, seed: int, out_init_rms: float) -> "LingBotTouchReadout":
        """Deterministic init that leaves the global RNG alone (identical in every rank and restart)."""
        generator = torch.Generator().manual_seed(seed)
        width = self.query_tokens.shape[1]
        for weight in (self.query_tokens, self.q.weight, self.kv.weight, self.proj.weight,
                       self.mlp[0].weight, self.mlp[2].weight):
            weight.copy_(_trunc_normal(weight.shape, 0.02, generator))
        # LayerNorm feeds the output map unit-RMS features, so this std gives tokens of RMS out_init_rms.
        self.out.weight.copy_(_trunc_normal(self.out.weight.shape, out_init_rms / math.sqrt(width), generator))
        for linear in (self.q, self.kv, self.proj, self.mlp[0], self.mlp[2], self.out):
            linear.bias.zero_()
        for norm in (self.norm1, self.norm2, self.norm_out):
            norm.weight.fill_(1.0)
            norm.bias.zero_()
        return self

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, length, _ = tokens.shape
        width = self.query_tokens.shape[1]
        head_dim = width // self.heads
        queries = self.query_tokens.unsqueeze(0).expand(batch, -1, -1)
        q = self.q(queries).view(batch, -1, self.heads, head_dim).transpose(1, 2)
        k, v = self.kv(self.norm1(tokens)).view(batch, length, 2, self.heads, head_dim).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, -1, width)
        queries = queries + self.proj(attended)
        queries = queries + self.mlp(self.norm2(queries))
        return self.out(self.norm_out(queries))


def _readout_kwargs(cfg: dict, out_dim: int) -> dict:
    bundle_dir = Path(os.path.expanduser(os.path.expandvars(str(cfg["bundle"]))))
    enc_cfg = json.loads((bundle_dir / "config.json").read_text())
    embed_dim = int(enc_cfg["embed_dim"])
    output_layers = enc_cfg["output_layers"]
    return dict(
        in_dim=embed_dim * len(output_layers),
        width=int(cfg.get("readout_width", 192)),
        heads=int(cfg.get("readout_heads", 3)),
        mlp_hidden=int(cfg.get("readout_mlp", 768)),
        num_queries=int(cfg.get("num_queries", 40)),
        out_dim=out_dim,
    )


class LingBotTouchTokens(nn.Module):
    """Tactile taxel window ``[B, T, hands * F, M]`` (normalized) -> ``[B, hands * num_queries, out_dim]``."""

    def __init__(self, cfg: dict, out_dim: int):
        super().__init__()
        self.cfg = dict(cfg)
        self.frames = int(cfg.get("frames", 16))
        self.num_queries = int(cfg.get("num_queries", 40))
        self.fingers = list(cfg.get("fingers", [0, 1]))
        self.num_points = int(cfg.get("num_points", 200))
        self.hands = int(cfg.get("hands", 1))
        self.expected_shape = (self.frames, self.hands * len(self.fingers), self.num_points)
        self.readout = nn.ModuleList(LingBotTouchReadout(**_readout_kwargs(cfg, out_dim)) for _ in range(self.hands))
        self.__dict__["_encoder"] = None  # built on first use, see the module docstring

    @torch.compiler.disable
    def encode(self, taxels: torch.Tensor) -> torch.Tensor:
        """Frozen encoder features ``[B, hands, L, C]``, fp32, no gradient."""
        if tuple(taxels.shape[1:]) != self.expected_shape:
            raise ValueError(f"tactile_taxels shape {tuple(taxels.shape)} != [B, {self.expected_shape}]")
        if self._encoder is None:
            self.__dict__["_encoder"] = _FrozenEncoder(
                self.cfg["repo"], self.cfg["bundle"], self.cfg.get("encoder_sha256"), self.fingers, self.num_points)
        hands = taxels.unflatten(2, (self.hands, len(self.fingers))).transpose(1, 2).flatten(0, 1)
        return self._encoder(hands).unflatten(0, (taxels.shape[0], self.hands))

    def forward(self, taxels: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        features = self.encode(taxels)
        # Autocast keeps every op consistent whatever dtype FSDP hands the readout's weights
        # (LayerNorm in fp32, matmuls and attention in bf16), avoiding a Float/BFloat16
        # LayerNorm dtype mismatch under FSDP.
        with torch.autocast(device_type=features.device.type, dtype=torch.bfloat16,
                            enabled=features.is_cuda, cache_enabled=False):
            tokens = torch.cat([readout(features[:, h]) for h, readout in enumerate(self.readout)], dim=1)
        return tokens.to(out_dtype)


def readout_init_state_dict(cfg: dict, out_dim: int) -> dict:
    """Initial readout values keyed by their names in LingbotVlaPolicy (``model.lingbot_touch.readout.*``)."""
    out = {}
    for h in range(int(cfg.get("hands", 1))):
        readout = LingBotTouchReadout(**_readout_kwargs(cfg, out_dim))
        readout.seeded_init_(int(cfg.get("init_seed", 20261127)) + h, float(cfg["out_init_rms"]))
        out.update({f"{PREFIX}readout.{h}.{k}": v for k, v in readout.state_dict().items()})
    return out


__all__ = ["LingBotTouchReadout", "LingBotTouchTokens", "readout_init_state_dict", "PREFIX"]
