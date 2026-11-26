"""Precompute everything that comes from frozen networks, so training only runs UNet(+LoRA) -> decoder -> losses.

cache/<name>.pt contains, for every frame of the identity take used by train/val:
  crops      uint8 (N,256,256,3) BGR   ground-truth face crops (training targets)
  z_full     fp16  (N,4,32,32)          SD-VAE latent (posterior mode, as upstream training) of the crop
  z_masked   fp16  (N,4,32,32)          latent of the lower-half-masked crop
  prompts    fp16  (N,50,384)           Whisper features per frame (same function as inference)
  mel        fp32  (T_mel,80)           Wav2Lip-style mel (80 frames/s) for the LatentSync SyncNet loss
  pose       fp32  (N,62)               normalised non-mouth landmarks (brows/nose/eyes/jaw-free) for ref matching
  mouth_open fp32  (N,)
  frame_idx  int   (N,)                 index in the processed identity video
plus the same fields for the idle bank (references at inference = idle frames, so training uses them too).

Usage: python -m talkinghead.train.cache
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from ..infer.avatar import crop_faces, load_segment
from ..models.musetalk import MuseTalk, MuseTalkConfig
from ..utils.common import DATA, MUSETALK_DIR, ROOT, get_logger, load_yaml
from ..utils.media import load_wav

log = get_logger("cache")
POSE_IDX = list(range(17, 48))  # brows, nose, eyes: rigid-ish, mouth-independent


def pose_descriptor(lm: np.ndarray) -> np.ndarray:
    p = lm[:, POSE_IDX, :].astype(np.float32)
    p = p - p.mean(axis=1, keepdims=True)
    p = p / np.linalg.norm(p, axis=(1, 2), keepdims=True)
    return p.reshape(len(p), -1)


def wav2lip_mel(wav16k: np.ndarray) -> np.ndarray:
    sys.path.insert(0, str(MUSETALK_DIR))
    from musetalk.data import audio as mt_audio  # noqa: E402

    return mt_audio.melspectrogram(wav16k).T.astype(np.float32)  # (T, 80)


@torch.no_grad()
def build_cache(name: str = "identity_v1") -> dict:
    cfg = load_yaml(ROOT / "configs" / "data.yaml")
    model = MuseTalk(MuseTalkConfig(), load_unet=False)
    take = "identity"
    faces = np.load(DATA / "processed" / take / "faces.npz")
    wav = load_wav(DATA / "processed" / take / "audio16k.wav")
    prompts_all = model.audio_prompts(wav).half().cpu()  # (T_video, 50, 384) for the whole take
    mel = wav2lip_mel(wav)
    out: dict = {"meta": {"take": take, "fps": 25, "prompts_frames": len(prompts_all)}}

    for split in ("train", "val", "idle_curated"):
        seg = cfg["splits"][split][0]
        frames, boxes = load_segment(take, seg["start"], seg["end"])
        i0 = int(round(seg["start"] * 25))
        idx = np.arange(i0, i0 + len(frames))
        crops, _ = crop_faces(frames, boxes)
        z_full, z_masked = [], []
        for b in range(0, len(crops), 32):
            xb = model._to_tensor(crops[b: b + 32])
            masked = (xb * 0.5 + 0.5) * model._half_mask * 2 - 1
            z_full.append(model.encode(xb, sample=False).half().cpu())
            z_masked.append(model.encode(masked, sample=False).half().cpu())
        lm = faces["landmarks"][idx]
        from ..data.faces import mouth_openness

        out[split] = {"crops": torch.from_numpy(crops), "z_full": torch.cat(z_full), "z_masked": torch.cat(z_masked),
                      "prompts": prompts_all[idx], "pose": torch.from_numpy(pose_descriptor(lm)),
                      "mouth_open": torch.from_numpy(mouth_openness(lm).astype(np.float32)),
                      "frame_idx": torch.from_numpy(idx)}
        log.info(f"{split}: {len(idx)} frames ({len(idx) / 25:.1f} s)")
    out["mel"] = torch.from_numpy(mel)
    path = ROOT / "cache" / f"{name}.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(out, path)
    log.info(f"saved {path} ({path.stat().st_size / 2**20:.0f} MiB)")
    return out


if __name__ == "__main__":
    build_cache()
