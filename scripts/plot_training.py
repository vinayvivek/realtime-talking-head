"""Training curves for a LoRA run -> docs/figures/<run>_training.png

Panels (each its own y-axis; never a dual axis): train L1, train VGG, train SyncNet loss (raw per step + EMA),
learning rate, val lower-face L1 (lower is better), val SyncNet cosine (higher is better). Step 0 = pretrained model;
the selected (best) checkpoint is marked and labelled.

Source: ckpt/<run>/train_log.jsonl if present, else the console log given with --log.
Usage: python scripts/plot_training.py --run E4a [--log runs/chain_e3b_e4a.log]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GRID, TEXT, TEXT2 = "#257de0", "#f47230", "#e6e6e6", "#191919", "#666666"


def load_train(run: str, log: Path | None) -> list[dict]:
    p = ROOT / "ckpt" / run / "train_log.jsonl"
    if p.exists():
        return [json.loads(line) for line in p.read_text().splitlines()]
    rows = []
    pat = re.compile(r"train \| step (\d+) l1=([\d.]+) vgg=([\d.]+) sync=([\d.]+) lr=([\d.e+-]+)")
    for line in log.read_text().splitlines():
        if m := pat.search(line):
            rows.append({"step": int(m[1]), "l1": float(m[2]), "vgg": float(m[3]), "sync": float(m[4]), "lr": float(m[5])})
    return rows


def ema(x: np.ndarray, a: float = 0.1) -> np.ndarray:
    out, v = np.empty_like(x), x[0]
    for i, xi in enumerate(x):
        v = a * xi + (1 - a) * v
        out[i] = v
    return out


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.set_xlabel("optimizer step", fontsize=8, color=TEXT2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    tr = load_train(args.run, Path(args.log) if args.log else None)
    hist = json.loads((ROOT / "ckpt" / args.run / "history.json").read_text())
    summ_p = ROOT / "ckpt" / args.run / "summary.json"
    summ = json.loads(summ_p.read_text()) if summ_p.exists() else {}
    cfg = json.loads((ROOT / "ckpt" / args.run / "config.json").read_text())

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), dpi=150)
    st = np.array([r["step"] for r in tr])
    for ax, key, title in zip(axes[0], ("l1", "vgg", "sync"),
                              ("Train L1 (pixel)", "Train VGG perceptual", "Train SyncNet loss  −log(cos)")):
        y = np.array([r[key] for r in tr])
        dense = len(st) > 200
        ax.plot(st, y, color=BLUE, alpha=0.25 if dense else 1.0, linewidth=1 if dense else 2)
        if dense:
            ax.plot(st, ema(y), color=BLUE, linewidth=2)
        style(ax, title + ("  (raw + EMA)" if dense else ""))

    ax = axes[1][0]
    ax.plot(st, [r["lr"] for r in tr], color=BLUE, linewidth=2)
    style(ax, "Learning rate (warm-up + cosine)")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    hs = np.array([h["step"] for h in hist])
    best_step = summ.get("best", {}).get("step")
    for ax, key, title, better in ((axes[1][1], "val_l1_lower", "Val lower-face L1 (held-out 12.3 s)", "lower"),
                                   (axes[1][2], "val_sync_cos", "Val SyncNet cosine (held-out)", "higher")):
        y = np.array([h[key] for h in hist])
        ax.plot(hs, y, color=BLUE, linewidth=2, marker="o", markersize=5, markerfacecolor="white", markeredgewidth=2)
        ax.axhline(y[0], color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate("pretrained", (hs[-1], y[0]), textcoords="offset points", xytext=(0, 4), ha="right",
                    fontsize=8, color=TEXT2)
        if best_step is not None and best_step in hs:
            k = int(np.where(hs == best_step)[0][0])
            ax.plot([hs[k]], [y[k]], marker="o", markersize=9, color=ORANGE, zorder=5,
                    markeredgecolor="white", markeredgewidth=2)
            near_end = k >= len(hs) - 2
            ax.annotate(f"selected ckpt\nstep {hs[k]}: {y[k]:.4f}", (hs[k], y[k]), textcoords="offset points",
                        xytext=(-10 if near_end else 8, 14 if better == "lower" else -30),
                        ha="right" if near_end else "left", fontsize=8, color=TEXT)
        style(ax, f"{title} — {better} is better")

    sub = (f"{args.run}: LoRA r{cfg['lora_rank']}, lr {cfg['lr']}, {cfg['max_steps']} steps × "
           f"{cfg['grad_accum'] * cfg['k_frames']} frames, decoder {cfg['decoder']}, "
           f"losses L1 + {cfg['w_vgg']}·VGG + {cfg['w_sync']}·Sync")
    if summ:
        sub += (f"   |   {summ['train_frames']} train frames ({summ['train_seconds']:.1f} s), "
                f"{summ['gpu_hours']:.2f} GPU-h, peak {summ['peak_vram_mb'] / 1024:.1f} GB")
    fig.suptitle(sub, x=0.01, ha="left", fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = ROOT / "docs" / "figures" / f"{args.run}_training.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
