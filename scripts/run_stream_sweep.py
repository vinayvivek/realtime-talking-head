"""E3c: streaming sweep over chunk size x lookahead with the final model (real-time paced feeding).

For each config: `repeats` runs -> TTFF, sustained FPS, per-frame latency p50/p95, GPU ms/frame (median, max).
The first run's streamed video is scored with LSE (speech part) to measure the quality cost of streaming.
Writes experiments/runs/E3c.json, rows E3c.<chunk>_<lookahead> in log.csv, and docs/figures/E3c_streaming.png.

Usage: python scripts/run_stream_sweep.py [--chunks 100 200 500] [--lookaheads 120 200 320] [--repeats 3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from talkinghead.eval.metrics import lse  # noqa: E402
from talkinghead.infer.offline import load_audio_segment  # noqa: E402
from talkinghead.stream.bench import build, run_stream, warmup  # noqa: E402
from talkinghead.stream.engine import SR, StreamConfig  # noqa: E402
from talkinghead.utils.common import load_yaml  # noqa: E402
from talkinghead.utils.exp_log import log_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", nargs="+", type=int, default=[100, 200, 500])
    ap.add_argument("--lookaheads", nargs="+", type=int, default=[120, 200, 320])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--lora", default="ckpt/E4a/lora_best.pt")
    ap.add_argument("--prompt-offset", type=int, default=0)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--tail-silence", type=float, default=1.0)
    args = ap.parse_args()

    cfg = load_yaml(ROOT / "configs" / "data.yaml")
    speech = load_audio_segment(cfg["splits"]["test_a"][0])
    wav = np.concatenate([speech, np.zeros(int(args.tail_silence * SR), np.float32)])  # speech starts at t=0
    model, av = build("taesd", str(ROOT / args.lora), "idle_curated")
    warmup(model, av, args.max_batch)

    results = []
    for ch in args.chunks:
        for la in args.lookaheads:
            scfg = StreamConfig(lookahead_ms=la, max_batch=args.max_batch, prompt_offset=args.prompt_offset)
            reps = []
            for r in range(args.repeats):
                torch.cuda.reset_peak_memory_stats()
                out = ROOT / "outputs" / "stream" / f"E3c_c{ch}_l{la}.mp4" if r == 0 else None
                reps.append(run_stream(model, av, wav, scfg, ch, unthrottled=False, out=out))
            agg = {"chunk_ms": ch, "lookahead_ms": la, "repeats": args.repeats}
            for k in ("ttff_ms", "sustained_fps", "frame_latency_ms_p50", "frame_latency_ms_p95",
                      "gpu_ms_per_generated_frame_p50", "peak_vram_mb",
                      "speech_to_frame_ms_p50", "speech_to_frame_ms_p95"):
                v = np.array([x[k] for x in reps], float)
                agg[f"{k}_median"], agg[f"{k}_max"], agg[f"{k}_min"] = float(np.median(v)), float(v.max()), float(v.min())
            agg["frames"] = reps[0]["frames"]
            agg["video"] = str(ROOT / "outputs" / "stream" / f"E3c_c{ch}_l{la}.mp4")
            results.append(agg)
            print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in agg.items()
                              if k.endswith("median") or k in ("chunk_ms", "lookahead_ms")}), flush=True)

    # persist timing BEFORE quality scoring so a scorer failure can never lose the timing runs
    (ROOT / "experiments" / "runs" / "E3c.json").write_text(json.dumps({"args": vars(args), "results": results},
                                                                     indent=2))
    # quality of the streamed output (speech part only: first 30 s), one SyncNet process for all configs
    del model
    torch.cuda.empty_cache()
    import subprocess

    clips = []
    for agg in results:
        clip = Path(agg["video"]).with_name(Path(agg["video"]).stem + "_speech.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", agg["video"], "-t", "30", "-c:v", "libx264", "-crf", "14",
                        "-c:a", "aac", str(clip)], check=True)
        clips.append(clip)
    for agg, s in zip(results, lse(clips)):
        agg.update({"lse_d": s.get("lse_d"), "lse_c": s.get("lse_c"), "offset": s.get("offset")})
        log_run(f"E3c.c{agg['chunk_ms']}_l{agg['lookahead_ms']}", "E3c", f"stream chunk {agg['chunk_ms']} ms, "
                f"lookahead {agg['lookahead_ms']} ms", "test_a(stream)", vars(args),
                {"lse_d": agg["lse_d"], "lse_c": agg["lse_c"], "fps": agg["sustained_fps_median"],
                 "ttff_ms": agg["ttff_ms_median"], "peak_vram_mb": agg["peak_vram_mb_max"], **agg})
    (ROOT / "experiments" / "runs" / "E3c.json").write_text(json.dumps({"args": vars(args), "results": results},
                                                                     indent=2))
    print("done")


if __name__ == "__main__":
    main()
