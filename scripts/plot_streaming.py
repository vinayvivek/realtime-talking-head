"""E3c streaming chart -> docs/figures/E3c_streaming.png

Panel 1: speech-to-frame latency (dot = p50, band to p95) per config. Panel 2: LSE-C of the streamed output,
with the offline (non-streaming) value as the dashed reference. Rows = chunk/lookahead configs; the selected
config is orange. Each panel has its own axis (no dual axis).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GRID, TEXT, TEXT2 = "#257de0", "#f47230", "#e6e6e6", "#191919", "#666666"
SELECTED = (100, 120)
OFFLINE_LSE_C = json.loads((ROOT / "experiments" / "runs" / "E4a.po0.json").read_text())["metrics"]["test_a_lse_c"]


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=9, color=TEXT)
    ax.grid(True, axis="x", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8, left=False)


def main() -> None:
    res = json.loads((ROOT / "experiments" / "runs" / "E3c.json").read_text())["results"]
    res = sorted(res, key=lambda r: (r["chunk_ms"], r["lookahead_ms"]))
    ys = list(range(len(res)))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150, sharey=True)
    for y, r in zip(ys, res):
        c = ORANGE if (r["chunk_ms"], r["lookahead_ms"]) == SELECTED else BLUE
        p50, p95 = r["speech_to_frame_ms_p50_median"], r["speech_to_frame_ms_p95_median"]
        a1.plot([p50, p95], [y, y], color=c, linewidth=3, alpha=0.35, solid_capstyle="round")
        a1.plot([p50], [y], marker="o", markersize=8, color=c, markeredgecolor="white", markeredgewidth=2)
        a1.annotate(f"{p50:.0f} / {p95:.0f}", (p95, y), textcoords="offset points", xytext=(6, -3), fontsize=7,
                    color=TEXT2)
        a2.plot([r["lse_c"]], [y], marker="o", markersize=8, color=c, markeredgecolor="white", markeredgewidth=2)
        a2.annotate(f"{r['lse_c']:.2f}", (r["lse_c"], y), textcoords="offset points", xytext=(0, 7), ha="center",
                    fontsize=7, color=TEXT2)
    a1.set_xlim(0, 1100)
    a1.axvline(600, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    a1.annotate("600 ms (assignment's E2E target)", (600, ys[0] + 0.45), fontsize=7, color=TEXT2, ha="center")
    style(a1, "Speech → frame latency, ms (dot p50, band to p95) ↓")
    a2.axvline(OFFLINE_LSE_C, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    a2.annotate(f"offline {OFFLINE_LSE_C:.2f}", (OFFLINE_LSE_C, ys[0] + 0.45), fontsize=7, color=TEXT2, ha="center")
    a2.set_xlim(4.2, 5.1)
    style(a2, "LSE-C of streamed output ↑ (sync quality)")
    a1.set_ylim(-0.6, len(res) - 0.1 + 0.4)
    a1.set_yticks(ys)
    a1.set_yticklabels([f"chunk {r['chunk_ms']} / look-ahead {r['lookahead_ms']}" for r in res], fontsize=8,
                       color=TEXT)
    fig.suptitle("E3c streaming on RTX 4050 Laptop: final model (LoRA + TAESD), real-time paced, median of 3 runs. "
                 "All configs sustain 25 fps; orange = selected.", x=0.01, ha="left", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = ROOT / "docs" / "figures" / "E3c_streaming.png"
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
