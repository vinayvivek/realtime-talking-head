"""Thin, explicit wrapper around MuseTalk 1.5 (UNet + SD-VAE + Whisper-tiny).

Reproduces upstream inference numerics (scripts/inference.py, models/vae.py, utils/audio_processor.py)
without upstream's import-time side effects (mmpose, cwd-relative paths), and exposes the pieces the
streaming engine and the trainer need separately:

  audio_prompts(wav)            -> (T, 50, 384) per-video-frame Whisper features (10 audio frames x 5 layers)
  encode_avatar(crops, refs)    -> (N, 8, 32, 32) = [latent(lower-half-masked crop) | latent(reference crop)]
  generate(latents8, prompts)   -> (B, 4, 32, 32) single-step UNet prediction (t = 0)
  decode(latents)               -> (B, 256, 256, 3) BGR uint8, via SD-VAE or TAESD decoder
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from ..utils.common import MODELS, get_logger

log = get_logger("musetalk")

CROP = 256
AUDIO_FPS = 50  # Whisper encoder frames per second


class PositionalEncoding(nn.Module):
    """Identical to musetalk.models.unet.PositionalEncoding (sinusoidal, d_model=384)."""

    def __init__(self, d_model: int = 384, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)].to(x.dtype)


@dataclass
class MuseTalkConfig:
    unet_path: str = str(MODELS / "musetalkV15" / "unet.pth")
    unet_config: str = str(MODELS / "musetalkV15" / "musetalk.json")
    vae_path: str = str(MODELS / "sd-vae")
    taesd_path: str = str(MODELS / "taesd")
    whisper_path: str = str(MODELS / "whisper")
    decoder: str = "sd-vae"          # "sd-vae" | "taesd"
    lora_path: str | None = None     # person-specific LoRA (E4); merged into the UNet -> zero inference overhead
    lora_rank: int = 16
    lora_alpha: int = 16
    dtype: str = "fp16"              # "fp16" | "fp32"
    audio_pad_left: int = 2          # upstream default: +-2 video frames of audio context
    audio_pad_right: int = 2
    fps: int = 25


class MuseTalk:
    def __init__(self, cfg: MuseTalkConfig | None = None, device: str = "cuda", load_unet: bool = True):
        from diffusers import AutoencoderKL, AutoencoderTiny, UNet2DConditionModel
        from transformers import AutoFeatureExtractor, WhisperModel

        self.cfg = cfg = cfg or MuseTalkConfig()
        self.device = torch.device(device)
        self.dtype = torch.float16 if cfg.dtype == "fp16" else torch.float32

        self.unet = None
        if load_unet:
            unet_cfg = json.loads(open(cfg.unet_config).read())
            self.unet = UNet2DConditionModel(**unet_cfg)
            self.unet.load_state_dict(torch.load(cfg.unet_path, map_location="cpu", weights_only=True))
            if cfg.lora_path:
                self._merge_lora(cfg)
            self.unet.to(self.device, self.dtype).eval().requires_grad_(False)

        # The SD-VAE encoder is always used: UNet inputs must live in the latent space it was trained on.
        self.vae = AutoencoderKL.from_pretrained(cfg.vae_path).to(self.device, self.dtype).eval()
        self.vae.requires_grad_(False)
        self.scaling = float(self.vae.config.scaling_factor)
        self.taesd = None
        if cfg.decoder == "taesd":
            self.taesd = AutoencoderTiny.from_pretrained(cfg.taesd_path).to(self.device, self.dtype).eval()
            self.taesd.requires_grad_(False)

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(cfg.whisper_path)
        self.whisper = WhisperModel.from_pretrained(cfg.whisper_path).encoder.to(self.device, self.dtype).eval()
        self.whisper.requires_grad_(False)
        self.pe = PositionalEncoding(384).to(self.device)
        self.timesteps = torch.tensor([0], device=self.device)
        self._half_mask = torch.zeros(1, 1, CROP, CROP, device=self.device)
        self._half_mask[..., : CROP // 2, :] = 1.0  # keep upper half, mask lower half (upstream get_mask_tensor)

    def _merge_lora(self, cfg: MuseTalkConfig) -> None:
        from peft import LoraConfig, set_peft_model_state_dict
        from peft.tuners.lora import LoraLayer

        self.unet.add_adapter(LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha,
                                         target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
        sd = torch.load(cfg.lora_path, map_location="cpu", weights_only=True)
        res = set_peft_model_state_dict(self.unet, sd)
        if getattr(res, "unexpected_keys", None):
            raise RuntimeError(f"unexpected LoRA keys: {res.unexpected_keys[:5]}")
        n = 0
        for m in self.unet.modules():
            if isinstance(m, LoraLayer):
                m.merge()  # W <- W + scale * B @ A (done in fp32 before the fp16 cast)
                n += 1
        log.info(f"merged LoRA {cfg.lora_path} into {n} UNet layers")

    # ------------------------------------------------------------------ audio
    @torch.no_grad()
    def whisper_hidden(self, wav16k: np.ndarray) -> torch.Tensor:
        """Encode audio in independent 30 s windows (upstream behaviour). Returns (1, n_audio_frames, 5, 384)."""
        seg = 30 * 16000
        feats = []
        for i in range(0, len(wav16k), seg):
            mel = self.feature_extractor(wav16k[i: i + seg], return_tensors="pt", sampling_rate=16000).input_features
            hs = self.whisper(mel.to(self.device, self.dtype), output_hidden_states=True).hidden_states
            feats.append(torch.stack(hs, dim=2))  # (1, 1500, 5, 384)
        return torch.cat(feats, dim=1)

    def prompts_from_hidden(self, hidden: torch.Tensor, n_samples: int) -> torch.Tensor:
        """Slice per-video-frame windows exactly as upstream `get_whisper_chunk`. Returns (T, 50, 384)."""
        fps, pl, pr = self.cfg.fps, self.cfg.audio_pad_left, self.cfg.audio_pad_right
        mult = AUDIO_FPS / fps
        n_frames = math.floor(n_samples / 16000 * fps)
        actual = math.floor(n_samples / 16000 * AUDIO_FPS)
        hidden = hidden[:, :actual]
        pad = math.ceil(mult)
        hidden = torch.cat([torch.zeros_like(hidden[:, : pad * pl]), hidden,
                            torch.zeros_like(hidden[:, : pad * 3 * pr])], dim=1)
        win = 2 * (pl + pr + 1)
        idx = (np.floor(np.arange(n_frames) * mult)).astype(int)
        clips = torch.stack([hidden[0, a: a + win] for a in idx])  # (T, 10, 5, 384)
        return rearrange(clips, "t c h w -> t (c h) w")

    def audio_prompts(self, wav16k: np.ndarray) -> torch.Tensor:
        return self.prompts_from_hidden(self.whisper_hidden(wav16k), len(wav16k))

    # ------------------------------------------------------------------ image <-> latent
    def _to_tensor(self, crops_bgr: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(crops_bgr[..., ::-1])).to(self.device)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        return (x - 0.5) / 0.5  # [-1, 1]

    @torch.no_grad()
    def encode(self, x: torch.Tensor, sample: bool = True, generator: torch.Generator | None = None) -> torch.Tensor:
        dist = self.vae.encode(x.to(self.dtype)).latent_dist
        z = dist.sample(generator=generator) if sample else dist.mean
        return self.scaling * z

    @torch.no_grad()
    def encode_avatar(self, crops_bgr: np.ndarray, refs_bgr: np.ndarray | None = None, batch: int = 16,
                      seed: int = 0) -> torch.Tensor:
        """(N,256,256,3) crops -> (N,8,32,32). `refs_bgr` defaults to the crops themselves (upstream).
        Upstream samples from the latent distribution; we do too, with a fixed seed for reproducibility."""
        refs_bgr = crops_bgr if refs_bgr is None else refs_bgr
        g = torch.Generator(device=self.device).manual_seed(seed)
        out = []
        for i in range(0, len(crops_bgr), batch):
            x = self._to_tensor(crops_bgr[i: i + batch])
            r = self._to_tensor(refs_bgr[i: i + batch])
            masked = (x * 0.5 + 0.5) * self._half_mask * 2 - 1  # mask in [0,1] space, then renormalise
            out.append(torch.cat([self.encode(masked, generator=g), self.encode(r, generator=g)], dim=1))
        return torch.cat(out)

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(self, latents8: torch.Tensor, prompts: torch.Tensor) -> torch.Tensor:
        assert self.unet is not None
        cond = self.pe(prompts.to(self.device, self.dtype))
        return self.unet(latents8.to(self.device, self.dtype), self.timesteps, encoder_hidden_states=cond).sample

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> np.ndarray:
        if self.taesd is not None:
            img = self.taesd.decode(latents.to(self.dtype)).sample  # TAESD consumes scaled latents
        else:
            img = self.vae.decode(latents.to(self.dtype) / self.scaling).sample
        img = (img / 2 + 0.5).clamp(0, 1)
        img = (img.permute(0, 2, 3, 1).float() * 255).round().to(torch.uint8).cpu().numpy()
        return img[..., ::-1].copy()  # RGB -> BGR
