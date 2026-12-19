"""LingBot-VLA (+ LingBot-Touch) policy adapter for UniVTAC closed-loop evaluation.

Follows the official LingBot-VLA RoboTwin chunking protocol (deploy/lingbot_robotwin_policy.py,
--use_length 50): infer a 50-step chunk, execute one action per environment step, then re-infer.
Observation mapping matches ``univtac_dataset.py``: head camera, plus wrist camera on
``camera_type == "all"`` tasks; state = ``joint[:8]``; actions are absolute ``qpos[:8]``.
Every step converts the two gel depth maps into one LingBot-Touch taxel row (``depth_to_taxels``)
and sends the 16-frame rolling window to ``lingbot_server.py`` running in an isolated LingBot-VLA
virtual environment (keeping Isaac Sim's Python/PyTorch environment completely separate).

Environment variables:
  LINGBOT_CHECKPOINT      Path to exported HF checkpoint directory (required).
  LINGBOT_VENV            Path to LingBot-VLA venv directory (default: <repo>/.venv).
  LINGBOT_PYTHON          Explicit path to LingBot-VLA python executable (overrides LINGBOT_VENV).
  LINGBOT_TOKENIZER_PATH  Optional override for Qwen2.5-VL tokenizer path.
  LINGBOT_NORM_STATS      Optional override for norm_stats.json path.
  LINGBOT_TOUCH_BUNDLE    Optional override for LingBot-Touch encoder bundle path.
  LINGBOT_SERVER_LOG      Optional path to redirect inference server logs.
  LINGBOT_RUNTIME_DIR     Directory for temporary server port file (default: system temp dir).
  LINGBOT_USE_LENGTH      Actions executed per chunk before re-inferring (default: 50).
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from .._base_policy import BasePolicy

_DIR = Path(__file__).resolve().parent
_CODE = _DIR.parents[3]  # repository root (lingbotvla/, deploy/, experiment/)
sys.path.insert(0, str(_CODE / "lingbotvla" / "data" / "vla_data"))
from lingbot_taxels import depth_to_taxels, taxel_window  # noqa: E402

FRAMES, SCALE_MM = 16, 2.0


def _resolve_server_python() -> tuple[str, str]:
    """Return (python_executable, bin_dir) for the isolated LingBot-VLA server environment."""
    if os.environ.get("LINGBOT_PYTHON"):
        py = Path(os.environ["LINGBOT_PYTHON"]).expanduser().resolve()
        return str(py), str(py.parent)
    if os.environ.get("LINGBOT_VENV"):
        venv = Path(os.environ["LINGBOT_VENV"]).expanduser().resolve()
        return str(venv / "bin" / "python"), str(venv / "bin")
    default_venv = _CODE / ".venv"
    if (default_venv / "bin" / "python").is_file():
        return str(default_venv / "bin" / "python"), str(default_venv / "bin")
    py = Path(sys.executable).resolve()
    return str(py), str(py.parent)


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _rgb(img) -> np.ndarray:
    arr = _np(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[..., :3])


def _enc(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    return {"dtype": str(a.dtype), "shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode()}


def _dec(v: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(v["data"]), dtype=np.dtype(v["dtype"])).reshape(v["shape"]).copy()


class _Server:
    def __init__(self, checkpoint: str):
        run_dir = Path(os.environ.get("LINGBOT_RUNTIME_DIR") or tempfile.gettempdir())
        run_dir.mkdir(parents=True, exist_ok=True)
        self.port_file = run_dir / f"lingbot_port_{os.getpid()}"
        self.port_file.unlink(missing_ok=True)

        py_exe, bin_dir = _resolve_server_python()
        env = dict(os.environ)
        # Strip simulator/caller Python environment variables so Isaac Sim cannot leak into the server venv.
        for k in ("PYTHONHOME", "LD_PRELOAD", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH"):
            env.pop(k, None)
        env.update(
            PYTHONPATH=str(_CODE),
            PYTHONNOUSERSITE="1",
            PYTHONUNBUFFERED="1",
            TOKENIZERS_PARALLELISM="false",
            PATH=f"{bin_dir}:{env.get('PATH', '')}",
        )

        cmd = [
            py_exe,
            str(_DIR / "lingbot_server.py"),
            "--checkpoint",
            checkpoint,
            "--port-file",
            str(self.port_file),
        ]
        if os.environ.get("LINGBOT_TOKENIZER_PATH"):
            cmd += ["--tokenizer-path", os.environ["LINGBOT_TOKENIZER_PATH"]]
        if os.environ.get("LINGBOT_NORM_STATS"):
            cmd += ["--norm-stats-file", os.environ["LINGBOT_NORM_STATS"]]
        if os.environ.get("LINGBOT_TOUCH_BUNDLE"):
            cmd += ["--touch-bundle", os.environ["LINGBOT_TOUCH_BUNDLE"]]

        log_path = os.environ.get("LINGBOT_SERVER_LOG")
        log = open(log_path, "ab") if log_path else None
        self.proc = subprocess.Popen(cmd, cwd=str(_CODE), env=env, stdout=log, stderr=subprocess.STDOUT)

        deadline = time.time() + 1200
        while not self.port_file.exists():
            if self.proc.poll() is not None:
                raise RuntimeError(f"lingbot server exited with code {self.proc.returncode} (see {log_path})")
            if time.time() > deadline:
                raise TimeoutError("lingbot server did not start within 1200 s")
            time.sleep(1)

        self.url = f"http://127.0.0.1:{int(self.port_file.read_text())}"
        with urllib.request.urlopen(self.url + "/meta", timeout=60) as r:
            self.meta = json.loads(r.read())
        print(f"[lingbotvla_lt] server {self.url} {self.meta}", flush=True)

    def post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def close(self) -> None:
        try:
            self.post("/shutdown", {})
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()
        self.port_file.unlink(missing_ok=True)


class Policy(BasePolicy):
    def __init__(self, args: dict):
        self.task_name = args["task_name"]
        sel = json.loads((_CODE / "experiment/univtac/selection.json").read_text())["tasks"][self.task_name]
        self.prompt = sel["prompt"]
        self.use_wrist = sel["camera_type"] == "all"
        self.use_length = int(os.environ.get("LINGBOT_USE_LENGTH", "50"))
        self.model = None
        self.server = _Server(os.environ["LINGBOT_CHECKPOINT"])
        self.touch = bool(self.server.meta["touch"])
        print(
            f"[lingbotvla_lt] task={self.task_name} wrist={self.use_wrist} touch={self.touch} "
            f"use_length={self.use_length} prompt={self.prompt!r}",
            flush=True,
        )
        self.reset()

    def reset(self):
        self._rows: list[np.ndarray] = []
        self._queue: list[np.ndarray] = []
        self._step = 0
        self._latency: list[float] = []

    def close(self):
        self.server.close()

    def _infer(self, observation: dict, qpos8: np.ndarray) -> np.ndarray:
        payload = {
            "head": _enc(_rgb(observation["observation"]["head"]["rgb"])),
            "state": _enc(qpos8),
            "prompt": self.prompt,
        }
        if self.use_wrist:
            payload["wrist"] = _enc(_rgb(observation["observation"]["wrist"]["rgb"]))
        if self.touch:
            rows = np.stack(self._rows)
            payload["taxels"] = _enc(taxel_window(rows, len(rows) - 1, FRAMES, SCALE_MM))
        t0 = time.perf_counter()
        chunk = _dec(self.server.post("/infer", payload)["chunk"])
        self._latency.append(time.perf_counter() - t0)
        if len(self._latency) == 1 or len(self._latency) % 10 == 0:
            print(f"[lingbotvla_lt] step {self._step} infer {np.median(self._latency):.3f} s", flush=True)
        return chunk

    def eval(self, task, observation):
        tac = observation["tactile"]
        self._rows.append(
            depth_to_taxels(_np(tac["left_tactile"]["depth"]), _np(tac["right_tactile"]["depth"])).astype(np.float16)
        )
        if not self._queue:
            qpos8 = _np(observation["embodiment"]["joint"])[:8].astype(np.float32).reshape(8)
            self._queue = list(self._infer(observation, qpos8)[: self.use_length])
        action = self._queue.pop(0)
        self._step += 1
        task.take_action(torch.from_numpy(action).to(task.device).float(), action_type="qpos")
