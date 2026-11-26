"""Shared helpers: paths, config loading, structured logging, timing, seeding."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "models"
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
EXPERIMENTS = ROOT / "experiments"
MUSETALK_DIR = ROOT / "third_party" / "MuseTalk"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable short hash of a config dict (used to tie results to exact settings)."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:10]


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "t": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "lvl": record.levelname,
            "mod": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "extra", None)
        if extra:
            payload.update(extra)
        return json.dumps(payload, default=str)


def get_logger(name: str, json_logs: bool | None = None) -> logging.Logger:
    """Human-readable logs by default; JSON lines when TH_JSON_LOGS=1."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    json_logs = json_logs if json_logs is not None else os.getenv("TH_JSON_LOGS") == "1"
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(_JsonFormatter() if json_logs else logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s | %(message)s", "%H:%M:%S"))
    logger.addHandler(h)
    logger.setLevel(os.getenv("TH_LOG_LEVEL", "INFO"))
    logger.propagate = False
    return logger


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@contextlib.contextmanager
def cuda_timer(store: dict[str, float], key: str, sync: bool = True) -> Iterator[None]:
    """Wall-clock timer that synchronises CUDA so GPU work is actually counted."""
    import torch

    if sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    yield
    if sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    store[key] = store.get(key, 0.0) + (time.perf_counter() - t0)


def run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess:
    """Run a subprocess with a list argv (no shell) and raise with stderr on failure."""
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr[-2000:]}")
    return p


def git_rev() -> str:
    try:
        return run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"]).stdout.strip()
    except Exception:
        return "nogit"


def sha256_file(path: str | Path, limit_mb: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        read = 0
        while chunk := f.read(1 << 20):
            h.update(chunk)
            read += 1
            if limit_mb and read >= limit_mb:
                break
    return h.hexdigest()[:16]
