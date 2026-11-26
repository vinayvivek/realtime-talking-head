"""Side-by-side before/after video: [A | B] full frames on top, [A mouth | B mouth] 2x zoom below, labels, audio.

Usage: python scripts/make_comparison.py --a E4.before --b E4a.after --split test_a \
          --label-a "pretrained" --label-b "fine-tuned (LoRA)" --out outputs/compare/test_a_before_after.mp4
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--split", default="test_a")
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    va = ROOT / "outputs" / "experiments" / args.a / f"{args.split}.mp4"
    vb = ROOT / "outputs" / "experiments" / args.b / f"{args.split}.mp4"
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    la, lb = args.label_a or args.a, args.label_b or args.b

    def lbl(t: str) -> str:
        return (f"drawtext=text='{t}':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8")

    # mouth crop: canvas is 720x720 with face centred at 42% height -> lower face ~ y 330..630, x 180..540
    fc = (f"[0:v]split[a0][a1];[1:v]split[b0][b1];"
          f"[a0]{lbl(la)}[A];[b0]{lbl(lb)}[B];"
          f"[a1]crop=360:300:180:330,scale=720:600[am];[b1]crop=360:300:180:330,scale=720:600[bm];"
          f"[A][B]hstack[top];[am][bm]hstack[bot];[top][bot]vstack,format=yuv420p[v]")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(va), "-i", str(vb), "-filter_complex", fc,
                    "-map", "[v]", "-map", "0:a", "-c:v", "libx264", "-crf", "18", "-c:a", "aac", "-shortest",
                    str(out)], check=True)
    print(out)


if __name__ == "__main__":
    main()
