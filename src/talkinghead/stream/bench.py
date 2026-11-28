"""Streaming benchmark: feed audio at real-time pace in chunks, record frames, report TTFF / FPS / latency.

The stream is: [lead_silence s of silence] + speech clip + [tail_silence s], so it also exercises the idle
state at both ends. The recorded frames are written with the fed audio, so the streamed output gets the same
LSE / identity evaluation as offline renders.

Usage:
  python -m talkinghead.stream.bench --chunk-ms 100 --lookahead-ms 120 --decoder taesd --out outputs/stream/run.mp4
  python -m talkinghead.stream.bench --unthrottled ...     # capacity: feed everything at once
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..infer.offline import idle_avatar, load_audio_segment
from ..models.musetalk import MuseTalk, MuseTalkConfig
from ..utils.common import ROOT, get_logger, load_yaml
from ..utils.media import VideoWriter, mux_audio
from .engine import SR, StreamConfig, StreamEngine

log = get_logger("bench")


def build(decoder: str, lora: str | None, idle_split: str):
    cfg = MuseTalkConfig(decoder=decoder, lora_path=lora)
    model = MuseTalk(cfg)
    av = idle_avatar(model, load_yaml(ROOT / "configs" / "data.yaml"), split=idle_split)
    av.prepare_fast()
    return model, av


def warmup(model: MuseTalk, av, batch: int) -> None:
    eng = StreamEngine(model, av, StreamConfig(max_batch=batch, lookahead_ms=120))
    eng.start()
    rng = np.random.default_rng(0)
    eng.push_audio((rng.standard_normal(SR) * 0.1).astype(np.float32))
    eng.end()
    eng.join()
    torch.cuda.synchronize()


def run_stream(model, av, wav: np.ndarray, scfg: StreamConfig, chunk_ms: int, unthrottled: bool,
               out: Path | None) -> dict:
    frames: dict[int, np.ndarray] = {}
    infos: dict[int, dict] = {}

    def on_frame(i, f, info):
        frames[i] = f
        infos[i] = info

    eng = StreamEngine(model, av, scfg, on_frame=on_frame)
    eng.start()
    n = int(chunk_ms * SR / 1000)
    t0 = time.perf_counter()

    def feed():
        for k, s in enumerate(range(0, len(wav), n)):
            if not unthrottled:  # real-time pacing: chunk k is delivered when its audio has been "spoken"
                target = t0 + (k + 1) * chunk_ms / 1000
                time.sleep(max(0.0, target - time.perf_counter()))
            eng.push_audio(wav[s: s + n])
        eng.end()

    th = threading.Thread(target=feed)
    th.start()
    th.join()
    eng.join()
    summ = eng.summary()
    # speech-to-frame latency: frame i shows audio spoken during [t0 + i*40ms, t0 + (i+1)*40ms) in real-time
    # pacing; latency = emit time - end of that interval (buffering + lookahead + queueing + compute)
    if not unthrottled:
        em = np.array(eng.stats.emit_times)
        spoken_end = t0 + (np.arange(len(em)) + 1) * 0.04
        s2f = (em - spoken_end) * 1000
        summ.update({"speech_to_frame_ms_p50": float(np.percentile(s2f, 50)),
                     "speech_to_frame_ms_p95": float(np.percentile(s2f, 95)),
                     "speech_to_frame_ms_max": float(s2f.max())})
    summ.update({"chunk_ms": chunk_ms, "unthrottled": unthrottled, "audio_s": len(wav) / SR,
                 "wall_s": time.perf_counter() - t0, "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20})
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        H, W = av.frames.shape[1:3]
        tmp = out.with_suffix(".noaudio.mp4")
        w = VideoWriter(tmp, (W, H))
        for i in range(len(frames)):
            w.write(frames[i])
        w.close()
        wav_path = out.with_suffix(".wav")
        sf.write(wav_path, wav, SR)
        mux_audio(tmp, wav_path, out)
        tmp.unlink()
        import json as _json

        out.with_suffix(".frames.json").write_text(_json.dumps([infos[i] for i in range(len(frames))]))
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_a")
    ap.add_argument("--decoder", default="taesd")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--idle-split", default="idle_curated")
    ap.add_argument("--chunk-ms", type=int, default=100)
    ap.add_argument("--lookahead-ms", type=int, default=120)
    ap.add_argument("--window-s", type=float, default=8.0)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--prompt-offset", type=int, default=0)
    ap.add_argument("--lead-silence", type=float, default=1.5)
    ap.add_argument("--tail-silence", type=float, default=1.5)
    ap.add_argument("--unthrottled", action="store_true")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    assert args.chunk_ms <= 500, "assignment contract: chunks of 500 ms or less"

    cfg = load_yaml(ROOT / "configs" / "data.yaml")
    speech = load_audio_segment(cfg["splits"][args.split][0])
    wav = np.concatenate([np.zeros(int(args.lead_silence * SR), np.float32), speech,
                          np.zeros(int(args.tail_silence * SR), np.float32)])
    model, av = build(args.decoder, args.lora, args.idle_split)
    warmup(model, av, args.max_batch)
    scfg = StreamConfig(lookahead_ms=args.lookahead_ms, window_s=args.window_s, max_batch=args.max_batch,
                        prompt_offset=args.prompt_offset)
    results = []
    for r in range(args.repeats):
        torch.cuda.reset_peak_memory_stats()
        out = Path(ROOT / args.out) if (args.out and r == 0) else None
        results.append(run_stream(model, av, wav, scfg, args.chunk_ms, args.unthrottled, out))
        log.info(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in results[-1].items()}))
    med = lambda k: float(np.median([r[k] for r in results]))  # noqa: E731
    worst = lambda k: float(np.max([r[k] for r in results]))  # noqa: E731
    print(f"\nStreaming benchmark ({len(results)} run(s), {args.chunk_ms} ms chunks, {args.lookahead_ms} ms lookahead, "
          f"real-time paced; median / worst):\n"
          f"  time-to-first-frame     {med('ttff_ms'):6.0f} / {worst('ttff_ms'):.0f} ms\n"
          f"  sustained fps           {med('sustained_fps'):6.1f}\n"
          f"  speech->frame p50       {med('speech_to_frame_ms_p50'):6.0f} / {worst('speech_to_frame_ms_p50'):.0f} ms\n"
          f"  speech->frame p95       {med('speech_to_frame_ms_p95'):6.0f} / {worst('speech_to_frame_ms_p95'):.0f} ms\n"
          f"  GPU per generated frame {med('gpu_ms_per_generated_frame_p50'):6.1f} ms (budget 40 ms)\n"
          f"  peak VRAM               {worst('peak_vram_mb') / 1024:6.2f} GB"
          + (f"\n  streamed video          {args.out}" if args.out else ""))
    (Path(ROOT / (args.out or "outputs/stream/bench")).with_suffix(".bench.json")).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
