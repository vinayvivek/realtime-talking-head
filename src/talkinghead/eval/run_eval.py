"""Evaluate a rendered experiment and append it to experiments/log.csv.

LSE is computed on the full clip AND on non-overlapping 10 s windows, so experiments can be compared
pairwise on identical windows (mean difference +- std) instead of on a single noisy number.

Usage (programmatic):  evaluate(exp_id, stage, variant, {"test_a": path, "test_b": path}, config)
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from ..utils.common import EXPERIMENTS, get_logger, run
from ..utils.exp_log import log_run
from .metrics import IdentityScorer, lse, recon_metrics

log = get_logger("eval")
WINDOW_S = 10.0


def _windows(video: Path, tmp: Path, win: float = WINDOW_S) -> list[Path]:
    dur = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                     str(video)]).stdout)
    out = []
    for k in range(int(dur // win)):
        p = tmp / f"{video.stem}_w{k}.mp4"
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{k * win:.3f}", "-t", f"{win:.3f}", "-i", str(video),
             "-c:v", "libx264", "-crf", "14", "-c:a", "aac", str(p)])
        out.append(p)
    return out


def sync_scores(videos: dict[str, Path]) -> dict:
    """Full-clip + windowed LSE for each split, in a single SyncNet process."""
    with tempfile.TemporaryDirectory(prefix="evalwin_") as td:
        tmp = Path(td)
        jobs: list[tuple[str, str, Path]] = []
        for split, v in videos.items():
            jobs.append((split, "full", Path(v)))
            jobs += [(split, f"w{k}", w) for k, w in enumerate(_windows(Path(v), tmp))]
        res = lse([j[2] for j in jobs])
    out: dict = {}
    for (split, tag, _), r in zip(jobs, res):
        if "error" in r:
            continue
        if tag == "full":
            out[f"{split}_lse_d"], out[f"{split}_lse_c"], out[f"{split}_offset"] = r["lse_d"], r["lse_c"], r["offset"]
        else:
            out.setdefault(f"{split}_win", []).append({"w": tag, "lse_d": r["lse_d"], "lse_c": r["lse_c"],
                                                       "offset": r["offset"]})
    for split in videos:
        w = out.get(f"{split}_win", [])
        if w:
            for k in ("lse_d", "lse_c"):
                a = np.array([x[k] for x in w])
                out[f"{split}_{k}_win_mean"], out[f"{split}_{k}_win_std"] = float(a.mean()), float(a.std(ddof=1))
    return out


def evaluate(exp_id: str, stage: str, variant: str, videos: dict[str, Path], config: dict,
             recon: tuple[Path, str, float] | None = None, extra: dict | None = None, notes: str = "",
             id_scorer: IdentityScorer | None = None) -> dict:
    metrics: dict = dict(extra or {})
    metrics.update(sync_scores(videos))
    scorer = id_scorer or IdentityScorer()
    for split, v in videos.items():
        idm = scorer.score_video(v)
        metrics.update({f"{split}_{k}": val for k, val in idm.items()})
    if recon is not None:
        rm = recon_metrics(*recon)
        metrics.update({f"recon_{k}": v for k, v in rm.items()})
        metrics.update({k: rm[k] for k in ("psnr", "ssim", "lpips", "lpips_mouth")})
    # headline columns = the official 30 s deliverable split
    head = "test_a" if "test_a" in videos else next(iter(videos))
    metrics.update({"lse_d": metrics.get(f"{head}_lse_d"), "lse_c": metrics.get(f"{head}_lse_c"),
                    "id_cos": metrics.get(f"{head}_id_cos")})
    full = log_run(exp_id, stage, variant, ",".join(videos), config, metrics, notes)
    brief = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in metrics.items() if not k.endswith("_win")}
    log.info(f"{exp_id}: {json.dumps(brief)}")
    return full


def paired_delta(exp_a: str, exp_b: str, split: str, key: str = "lse_c") -> dict:
    """Window-paired difference B - A (same windows). Returns mean, std, n, and #windows improved."""
    ra = json.loads((EXPERIMENTS / "runs" / f"{exp_a}.json").read_text())["metrics"][f"{split}_win"]
    rb = json.loads((EXPERIMENTS / "runs" / f"{exp_b}.json").read_text())["metrics"][f"{split}_win"]
    a = {x["w"]: x[key] for x in ra}
    b = {x["w"]: x[key] for x in rb}
    d = np.array([b[w] - a[w] for w in a if w in b])
    better = (d > 0).sum() if key == "lse_c" else (d < 0).sum()
    return {"mean": float(d.mean()), "std": float(d.std(ddof=1)) if len(d) > 1 else 0.0, "n": int(len(d)),
            "n_improved": int(better)}
