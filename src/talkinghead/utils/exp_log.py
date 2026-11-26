"""Append-only experiment log: experiments/log.csv (flat, one row per run) + experiments/runs/<id>.json (full)."""
from __future__ import annotations

import csv
import json
import time
from typing import Any

from .common import EXPERIMENTS, config_hash, git_rev

COLUMNS = ["exp_id", "time", "stage", "variant", "dataset", "config_hash", "git",
           "lse_d", "lse_c", "id_cos", "psnr", "ssim", "lpips", "lpips_mouth", "fps", "ttff_ms",
           "peak_vram_mb", "gpu_hours", "notes"]


def log_run(exp_id: str, stage: str, variant: str, dataset: str, config: dict[str, Any],
            metrics: dict[str, Any], notes: str = "") -> dict[str, Any]:
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    (EXPERIMENTS / "runs").mkdir(exist_ok=True)
    row = {"exp_id": exp_id, "time": time.strftime("%Y-%m-%d %H:%M"), "stage": stage, "variant": variant,
           "dataset": dataset, "config_hash": config_hash(config), "git": git_rev(), "notes": notes}
    for k in COLUMNS:
        if k in metrics and k not in row:
            v = metrics[k]
            row[k] = round(v, 4) if isinstance(v, float) else v
    path = EXPERIMENTS / "log.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    full = {**row, "config": config, "metrics": metrics}
    (EXPERIMENTS / "runs" / f"{exp_id}.json").write_text(json.dumps(full, indent=2, default=str))
    return full
