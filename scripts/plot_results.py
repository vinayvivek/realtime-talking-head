"""Experiment comparison chart -> docs/figures/results.png

Small multiples (one panel per metric, each its own axis): rows = experiments, dot = full-clip value on test_a,
whisker = 10 s window mean +- std (LSE only). Ground truth (real video) is the dashed reference line.
Highlighted rows (orange) are the before/after pair.

Usage: python scripts/plot_results.py --exps E1 E3b E2a E2c E4.before E4a.after --highlight E4.before E4a.after
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GRID, TEXT, TEXT2 = "#257de0", "#f47230", "#e6e6e6", "#191919", "#666666"
PANELS = [("lse_c", "LSE-C ↑ (sync confidence)", "test_a_lse_c_win"),
          ("lse_d", "LSE-D ↓ (sync distance)", "test_a_lse_d_win"),
          ("id", "ArcFace cosine ↑ (identity)", None),
          ("lpips_mouth", "LPIPS mouth ↓ (recon vs real)", None),
          ("fps", "Offline FPS ↑ (RTX 4050 Laptop)", None)]


def load(exp: str) -> dict:
    return json.loads((ROOT / "experiments" / "runs" / f"{exp}.json").read_text())["metrics"]


def value(m: dict, key: str):
    return {"lse_c": m.get("test_a_lse_c"), "lse_d": m.get("test_a_lse_d"), "id": m.get("test_a_id_cos"),
            "lpips_mouth": m.get("lpips_mouth"), "fps": m.get("fps")}[key]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--highlight", nargs="*", default=[])
    ap.add_argument("--out", default="docs/figures/results.png")
    args = ap.parse_args()
    gt = load("GT")
    rows = [(e, load(e)) for e in args.exps]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(3.1 * len(PANELS), 0.42 * len(rows) + 1.6), dpi=150,
                             sharey=True)
    ys = list(range(len(rows)))[::-1]
    for ax, (key, title, wkey) in zip(axes, PANELS):
        for y, (e, m) in zip(ys, rows):
            v = value(m, key)
            if v is None:
                continue
            c = ORANGE if e in args.highlight else BLUE
            if wkey and f"{wkey}" not in ("",):
                mu, sd = m.get(f"{wkey.replace('_win', '')}_win_mean"), m.get(f"{wkey.replace('_win', '')}_win_std")
                if mu is not None:
                    ax.plot([mu - sd, mu + sd], [y, y], color=c, linewidth=2, alpha=0.35, solid_capstyle="round")
            ax.plot([v], [y], marker="o", markersize=8, color=c, markeredgecolor="white", markeredgewidth=2, zorder=3)
            ax.annotate(f"{v:.3g}", (v, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7,
                        color=TEXT2)
        g = value(gt, key)
        if g is not None and key != "fps":
            ax.axvline(g, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
            ax.annotate("real video", (g, ys[0] + 0.45), fontsize=7, color=TEXT2, ha="center")
        # honest scales: never let autoscale blow a negligible difference up to full width
        vals = [value(m, key) for _, m in rows] + ([g] if g is not None and key != "fps" else [])
        if wkey:
            base = wkey.replace("_win", "")
            for _, m in rows:
                mu, sd = m.get(f"{base}_win_mean"), m.get(f"{base}_win_std")
                if mu is not None:
                    vals += [mu - sd, mu + sd]
        vals = [v for v in vals if v is not None]
        lo, hi = min(vals), max(vals)
        if key == "fps":
            lo = 0.0
        min_span = 0.15 * max(abs(hi), 1e-9)
        if hi - lo < min_span:
            c = (hi + lo) / 2
            lo, hi = c - min_span / 2, c + min_span / 2
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(title, loc="left", fontsize=9, color=TEXT)
        ax.grid(True, axis="x", color=GRID)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(colors=TEXT2, labelsize=8, left=False)
        ax.set_ylim(-0.7, len(rows) - 0.2)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([e for e, _ in rows], fontsize=8, color=TEXT)
    fig.suptitle("test_a (30 s, never trained on). Dot = full clip; band = 10 s window mean ± std. "
                 "Orange = before/after pair.", x=0.01, ha="left", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
