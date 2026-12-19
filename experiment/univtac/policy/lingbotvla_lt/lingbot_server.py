"""Localhost HTTP inference server for LingBot-VLA (+ LingBot-Touch) on UniVTAC.

Runs inside the isolated LingBot-VLA virtual environment (Python 3.11 / PyTorch 2.5.1) so
simulator environments (e.g., Isaac Sim on Python 3.10) remain fully isolated.

Loading and preprocessing follow the official RoboTwin server (deploy/lingbot_robotwin_policy.py):
config from the HF export + the run's lingbotvla_cli.yaml, eager attention, bf16 weights,
PIL-resized images passed through the Qwen2.5-VL processor, bounds_99 normalization, 10 flow steps.

Endpoints:
  POST /infer     {head, wrist?, state[8], prompt, taxels?[16, 2, 200]} -> {chunk: [50, 8]}
  GET  /meta      Model metadata JSON
  POST /shutdown  Graceful shutdown
Arrays are encoded as {"dtype", "shape", "data": base64}.
"""
import argparse
import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from transformers import AutoConfig

from deploy.lingbot_robotwin_policy import LingBotVlaInferencePolicy, load_model_weights, merge_qwen_config
from lerobot.configs.policies import PreTrainedConfig
from lingbotvla.data.vla_data.transform import Normalizer, prepare_images, prepare_language, prepare_state
from lingbotvla.models import build_processor


def dec(v):
    return np.frombuffer(base64.b64decode(v["data"]), dtype=np.dtype(v["dtype"])).reshape(v["shape"]).copy()


def enc(a):
    a = np.ascontiguousarray(a)
    return {"dtype": str(a.dtype), "shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode()}


class Model:
    def __init__(
        self,
        ckpt: str,
        seed: int,
        tokenizer_path: str | None = None,
        norm_stats_file: str | None = None,
        touch_bundle: str | None = None,
    ):
        torch.manual_seed(seed)
        config = PreTrainedConfig.from_pretrained(ckpt)
        cli_yaml = Path(ckpt).parent.parent.parent / "lingbotvla_cli.yaml"
        with open(cli_yaml) as f:
            train_cfg = yaml.safe_load(f)
        merged = dict(train_cfg["model"])
        merged.update(train_cfg["train"])
        for k, v in merged.items():
            setattr(config, k, getattr(config, k, v))
        if touch_bundle and getattr(config, "lingbot_touch", None):
            lt_cfg = dict(config.lingbot_touch)
            lt_cfg["bundle"] = touch_bundle
            config.lingbot_touch = lt_cfg
        config.attention_implementation = "eager"
        base = tokenizer_path or train_cfg["model"]["tokenizer_path"]
        config.tokenizer_path = base
        config = merge_qwen_config(config, AutoConfig.from_pretrained(base))
        self.processor = build_processor(base)
        self.policy = LingBotVlaInferencePolicy(config, tokenizer_path=base)
        load_model_weights(self.policy, ckpt, strict=True)
        self.policy = self.policy.cuda().eval().to(torch.bfloat16)
        self.config = config
        self.data_cfg = train_cfg["data"]
        self.action_dim = int(train_cfg["train"]["action_dim"])
        self.img_size = int(self.data_cfg.get("img_size", 224))
        stats_path = norm_stats_file or self.data_cfg["norm_stats_file"]
        with open(stats_path) as f:
            stats = json.load(f)["norm_stats"]
        nt = self.data_cfg["norm_type"]
        self.normalizer = Normalizer(
            norm_stats=stats,
            from_file=True,
            data_type="customized",
            norm_type={"observation.state": nt, "action": nt},
        )
        self.touch = bool(getattr(config, "lingbot_touch", None))
        self.meta = {
            "ckpt": ckpt,
            "touch": self.touch,
            "action_dim": self.action_dim,
            "chunk": int(config.n_action_steps),
            "img_size": self.img_size,
        }

    def _image(self, rgb: np.ndarray) -> torch.Tensor:
        img = Image.fromarray(rgb).resize((self.img_size, self.img_size), Image.BILINEAR)
        x = torch.from_numpy(np.transpose(np.array(img), (2, 0, 1)) / 255.0)
        return (x * 255).to(torch.uint8)

    @torch.no_grad()
    def infer(self, p: dict) -> np.ndarray:
        images = {"base_0_rgb": self._image(dec(p["head"]))}
        if "wrist" in p:
            images["left_wrist_0_rgb"] = self._image(dec(p["wrist"]))
        state = self.normalizer.normalize(
            {"observation.state": torch.from_numpy(dec(p["state"]).astype(np.float32))}
        )
        obs = {"image": images, "state": state["observation.state"].to(torch.float32), "prompt": [p["prompt"]]}
        state = prepare_state(self.config, obs)
        lang_tokens, lang_masks = prepare_language(self.config, self.processor.tokenizer, obs)
        imgs, img_masks, _ = prepare_images(self.config, self.processor.image_processor, obs)
        taxels = None
        if self.touch:
            taxels = torch.from_numpy(dec(p["taxels"]).astype(np.float32))[None].cuda()
        actions = self.policy.model.sample_actions(
            imgs[None].to(torch.bfloat16).cuda(),
            img_masks[None].cuda(),
            lang_tokens[None].cuda(),
            lang_masks[None].cuda(),
            state[None].to(torch.bfloat16).cuda(),
            tactile_taxels=taxels,
        )
        a = actions[0, :, : self.action_dim].float().cpu()
        return np.asarray(self.normalizer.unnormalize({"action": a})["action"], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="Exported HF checkpoint directory.")
    ap.add_argument("--port-file", default=None, help="Optional path to write the bound port.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0, help="Port to bind (0 = ephemeral free port).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer-path", default=None, help="Override tokenizer path from lingbotvla_cli.yaml.")
    ap.add_argument("--norm-stats-file", default=None, help="Override norm_stats_file from lingbotvla_cli.yaml.")
    ap.add_argument("--touch-bundle", default=None, help="Override LingBot-Touch encoder bundle path.")
    args = ap.parse_args()

    model = Model(
        args.checkpoint,
        args.seed,
        tokenizer_path=args.tokenizer_path,
        norm_stats_file=args.norm_stats_file,
        touch_bundle=args.touch_bundle,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _reply(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._reply(model.meta)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/shutdown":
                self._reply({"ok": True})
                threading.Thread(target=server.shutdown).start()
                return
            self._reply({"chunk": enc(model.infer(payload))})

    server = HTTPServer((args.host, args.port), Handler)
    bound_port = server.server_address[1]
    if args.port_file:
        tmp = args.port_file + ".tmp"
        Path(tmp).write_text(str(bound_port))
        os.replace(tmp, args.port_file)
    print(f"[lingbot_server] ready on {args.host}:{bound_port}, {model.meta}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
