"""Offline renderer: audio file + avatar -> lip-synced mp4 (>=512^2), with per-stage timing.

Two base-frame modes:
  avatar  (deliverable)  base frames = identity idle bank, ping-pong looped; reference = base frame.
  recon   (evaluation)   base frames = the test take's own frames (GT video), reference = a closed-mouth
                         frame from the same take's silent lead-in (never the GT frame -> no mouth leakage).

Usage:
  python -m talkinghead.infer.offline --audio-split test_a --mode avatar --out outputs/e1/test_a.mp4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..utils.common import DATA, ROOT, cuda_timer, get_logger, load_yaml, run
from ..utils.media import VideoWriter, load_wav, mux_audio
from ..models.musetalk import MuseTalk, MuseTalkConfig
from .avatar import Avatar, build_avatar, crop_faces, load_segment

log = get_logger("offline")


def split_segments(split: str, data_cfg: dict) -> list[dict]:
    return data_cfg["splits"][split]


def load_audio_segment(seg: dict, sr: int = 16000) -> np.ndarray:
    wav = load_wav(DATA / "processed" / seg["take"] / "audio16k.wav", sr)
    return wav[int(seg["start"] * sr): int(seg["end"] * sr)]


def idle_avatar(model: MuseTalk, data_cfg: dict, split: str = "idle", **kw) -> Avatar:
    frames, boxes = [], []
    for seg in data_cfg["splits"][split]:
        f, b = load_segment(seg["take"], seg["start"], seg["end"])
        frames.append(f)
        boxes.append(b)
    return build_avatar(np.concatenate(frames), np.concatenate(boxes), model,
                        src={"mode": "avatar", "segments": data_cfg["splits"][split]}, **kw)


def recon_avatar(model: MuseTalk, seg: dict, ref_window: tuple[float, float] = (0.0, 1.9), **kw) -> Avatar:
    frames, boxes = load_segment(seg["take"], seg["start"], seg["end"])
    rf, rb = load_segment(seg["take"], *ref_window)
    ref_crops, _ = crop_faces(rf, rb, kw.get("extra_margin", 10))
    refs = ref_crops[np.arange(len(frames)) % len(ref_crops)]
    return build_avatar(frames, boxes, model, refs=refs,
                        src={"mode": "recon", "segment": seg, "ref_window": ref_window}, **kw)


def render(model: MuseTalk, avatar: Avatar, wav16k: np.ndarray, out_video: Path, batch: int = 16,
           audio_for_mux: Path | None = None, loop: bool = True, prompt_offset: int = 0) -> dict:
    """Generate one frame per 40 ms of audio. Returns timing stats (seconds and ms/frame).

    prompt_offset: frame i is driven by audio prompt i - prompt_offset (clamped). Positive values delay the
    mouth relative to the audio; used to cancel a measured model-side A/V offset (E2).
    """
    out_video.parent.mkdir(parents=True, exist_ok=True)
    t: dict[str, float] = {}
    with cuda_timer(t, "audio_features"):
        prompts = model.audio_prompts(wav16k)
    n = len(prompts) if loop else min(len(prompts), len(avatar))
    H, W = avatar.frames.shape[1:3]
    tmp = out_video.with_suffix(".noaudio.mp4")
    writer = VideoWriter(tmp, (W, H), fps=model.cfg.fps)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for s in range(0, n, batch):
        idx = list(range(s, min(s + batch, n)))
        lat = avatar.latents[[avatar.cycle_index(i) for i in idx]]
        pidx = np.clip(np.array(idx) - prompt_offset, 0, len(prompts) - 1)
        with cuda_timer(t, "unet"):
            pred = model.generate(lat, prompts[pidx])
        with cuda_timer(t, "decode"):
            faces = model.decode(pred)
        with cuda_timer(t, "compose", sync=False):
            frames = [avatar.compose(i, f) for i, f in zip(idx, faces)]
        with cuda_timer(t, "encode_write", sync=False):
            for fr in frames:
                writer.write(fr)
    writer.close()
    wall = time.perf_counter() - t0
    if audio_for_mux is not None:
        mux_audio(tmp, audio_for_mux, out_video)
        tmp.unlink()
    else:
        tmp.rename(out_video)
    stats = {"frames": n, "wall_s": wall, "fps": n / wall,
             "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
             **{f"{k}_ms_per_frame": v * 1000 / n for k, v in t.items()}}
    log.info(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in stats.items()}))
    return stats


def write_audio_clip(seg: dict, out: Path) -> Path:
    """Cut the 48 kHz audio for muxing (keeps deliverable audio quality)."""
    src = DATA / "processed" / seg["take"] / "audio48k.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{seg['start']:.3f}", "-to", f"{seg['end']:.3f}", "-i", str(src),
         "-c:a", "pcm_s16le", str(out)])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-split", default="test_a")
    ap.add_argument("--mode", choices=["avatar", "recon"], default="avatar")
    ap.add_argument("--decoder", choices=["sd-vae", "taesd"], default="taesd")
    ap.add_argument("--lora", default=None, help="person-specific LoRA (merged at load)")
    ap.add_argument("--idle-split", default="idle_curated")
    ap.add_argument("--prompt-offset", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data_cfg = load_yaml(ROOT / "configs" / "data.yaml")
    seg = split_segments(args.audio_split, data_cfg)[0]
    model = MuseTalk(MuseTalkConfig(decoder=args.decoder, lora_path=args.lora))
    av = (idle_avatar(model, data_cfg, split=args.idle_split) if args.mode == "avatar"
          else recon_avatar(model, seg))
    out = ROOT / args.out
    aud = write_audio_clip(seg, out.with_suffix(".wav"))
    stats = render(model, av, load_audio_segment(seg), out, batch=args.batch, audio_for_mux=aud,
                   loop=args.mode == "avatar", prompt_offset=args.prompt_offset)
    (out.with_suffix(".json")).write_text(json.dumps({"args": vars(args), "timing": stats}, indent=2))
    from ..utils.media import probe

    pr = probe(out)
    v = next(st for st in pr["streams"] if st["codec_type"] == "video")
    a = next((st for st in pr["streams"] if st["codec_type"] == "audio"), None)
    print(f"\nSaved {args.out}: {v['width']}x{v['height']}, {float(pr['format']['duration']):.2f} s, "
          f"{v.get('nb_frames')} frames @ 25 fps, audio {'yes' if a else 'MISSING'}, "
          f"rendered at {stats['fps']:.1f} fps")


if __name__ == "__main__":
    main()
