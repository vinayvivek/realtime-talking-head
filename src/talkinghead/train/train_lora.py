"""Person-specific LoRA fine-tuning of the MuseTalk 1.5 UNet on a single identity video (fits 6 GB).

Recipe = upstream MuseTalk stage-2 losses, adapted to one identity and one consumer GPU:
  pred   = decoder(UNet_LoRA([z_masked(target) | z_ref], whisper_prompt))       (single step, t=0)
  loss   = L1(pred, gt) + w_vgg * VGG19-pyramid(pred, gt) + w_sync * SyncNet16(pred window, mel)
  - 16-frame windows (SyncNet needs 16); only K contiguous frames are generated + back-propagated, the rest
    of the window is ground truth (upstream's memory trick, `frames_left_index..frames_right_index`).
  - references: pose-matched frames from the IDLE BANK (exactly the reference distribution at inference),
    excluding the target's own frame. Upstream samples refs from the same clip.
  - frozen: SD-VAE, Whisper, SyncNet, VGG. Trainable: LoRA (rank r) on UNet attention q/k/v/out.
  - decoder for the pixel losses: sd-vae (upstream) or taesd (matches a TAESD deployment, ~10x cheaper).
Validation every `val_every` steps on the held-out val block (identity 97.0-109.3 s): mouth-region L1 and
SyncNet cosine on fully generated 16-frame windows. Best checkpoint by val composite; all checkpoints kept.

Usage: python -m talkinghead.train.train_lora --config configs/train_lora.yaml --run-id E4a
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

from ..models.musetalk import MuseTalk, MuseTalkConfig
from ..utils.common import MODELS, MUSETALK_DIR, ROOT, config_hash, get_logger, load_yaml, seed_everything

log = get_logger("train")
SYNC_MEL_STEPS = math.ceil(16 / 5 * 16)  # 52, as upstream


def load_sync_and_vgg(device, dtype):
    sys.path.insert(0, str(MUSETALK_DIR))
    from omegaconf import OmegaConf

    from musetalk.loss import vgg_face  # noqa: E402
    from musetalk.models.syncnet import SyncNet  # noqa: E402

    scfg = OmegaConf.load(MUSETALK_DIR / "configs" / "training" / "syncnet.yaml")
    sync = SyncNet(OmegaConf.to_container(scfg.model))
    sd = torch.load(MODELS / "syncnet" / "latentsync_syncnet.pt", map_location="cpu", weights_only=False)
    sync.load_state_dict(sd["state_dict"])
    sync.to(device, dtype).eval().requires_grad_(False)
    vgg = vgg_face.Vgg19().to(device).eval().requires_grad_(False)
    pyramid = vgg_face.ImagePyramide([1, 0.5, 0.25, 0.125], 3).to(device)
    return sync, vgg, pyramid


def vgg_loss(vgg, pyramid, pred, gt):
    """Upstream: bilinear resize to 224, 4-scale pyramid, mean L1 over 5 VGG19 layers (weights 1)."""
    pr = pyramid(F.interpolate(pred, size=(224, 224), mode="bilinear", align_corners=False))
    gr = pyramid(F.interpolate(gt, size=(224, 224), mode="bilinear", align_corners=False))
    loss = 0.0
    for s in (1, 0.5, 0.25, 0.125):
        xv, yv = vgg(pr[f"prediction_{s}"]), vgg(gr[f"prediction_{s}"])
        loss = loss + sum(torch.abs(a - b.detach()).mean() for a, b in zip(xv, yv)) / 5
    return loss


def sync_cos(sync, frames16, mel):
    """frames16: (B,16,3,256,256) in [-1,1]; mel (B,1,80,52). Returns cosine sim (B,) clamped to [0,1]."""
    v = rearrange(frames16, "b f c h w -> b (f c) h w")[:, :, 128:, :]
    ve = sync.get_image_embed(v)
    ae = sync.get_audio_embed(mel)
    return F.cosine_similarity(ae, ve).clamp(0, 1)


class IdentityData:
    def __init__(self, cache: dict, device, ref_topk: int = 20):
        self.c, self.dev = cache, device
        self.mel = cache["mel"]
        idle = cache["idle_curated"]
        self.idle_pose = idle["pose"].to(device)
        self.idle_z = idle["z_full"].to(device)
        self.split = {s: {k: (v.to(device) if k != "crops" else v) for k, v in cache[s].items()} for s in ("train", "val")}
        # reference candidates: top-k pose-similar idle frames for every train/val frame
        self.refs = {}
        for s, d in self.split.items():
            sim = d["pose"] @ self.idle_pose.T
            self.refs[s] = sim.topk(ref_topk, dim=1).indices
        self.ref_topk = ref_topk

    def gt(self, split: str, idx: np.ndarray) -> torch.Tensor:
        crops = self.split[split]["crops"][idx].numpy()[..., ::-1].copy()
        x = torch.from_numpy(crops).to(self.dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        return x

    def mel_window(self, split: str, first_local: int) -> torch.Tensor:
        fidx = int(self.split[split]["frame_idx"][first_local])
        s = int(80.0 * (fidx / 25.0))
        m = self.mel[s: s + SYNC_MEL_STEPS]
        if len(m) < SYNC_MEL_STEPS:
            m = F.pad(m, (0, 0, 0, SYNC_MEL_STEPS - len(m)))
        return m.T[None, None].to(self.dev)  # (1,1,80,52)

    def inputs(self, split: str, idx: np.ndarray, rng: random.Random, deterministic: bool = False):
        d = self.split[split]
        if deterministic:
            r = self.refs[split][idx, 0]
        else:
            r = torch.stack([self.refs[split][i, rng.randrange(self.ref_topk)] for i in idx])
        z = torch.cat([d["z_masked"][idx], self.idle_z[r]], dim=1)
        return z, d["prompts"][idx]


def decode(model: MuseTalk, z: torch.Tensor, decoder: str) -> torch.Tensor:
    if decoder == "taesd":
        return model.taesd.decode(z).sample.clamp(-1, 1)
    return model.vae.decode(z / model.scaling).sample.clamp(-1, 1)


def evaluate_val(model, data, cfg, sync, decoder: str) -> dict:
    """Fully generated 16-frame windows on the held-out val block (no GT mixing)."""
    model.unet.eval()
    n = len(data.split["val"]["frame_idx"])
    l1s, coss = [], []
    rng = random.Random(0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, n - 16, 16):
            idx = np.arange(s, s + 16)
            preds = []
            for c in range(0, 16, cfg["k_frames"]):
                z, p = data.inputs("val", idx[c: c + cfg["k_frames"]], rng, deterministic=True)
                out = model.unet(z, model.timesteps, encoder_hidden_states=model.pe(p.to(z.dtype))).sample
                preds.append(decode(model, out, decoder).float())
            pred = torch.cat(preds)
            gt = data.gt("val", idx)
            l1s.append(float(torch.abs(pred[:, :, 128:] - gt[:, :, 128:]).mean()))  # lower half = mouth region
            coss.append(float(sync_cos(sync, pred[None].to(torch.bfloat16), data.mel_window("val", s).to(torch.bfloat16))))
    model.unet.train()
    return {"val_l1_lower": float(np.mean(l1s)), "val_sync_cos": float(np.mean(coss)), "val_windows": len(l1s)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "train_lora.yaml"))
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--override", nargs="*", default=[], help="key=value overrides")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    for kv in args.override:
        k, v = kv.split("=", 1)
        cfg[k] = type(cfg[k])(v) if k in cfg and not isinstance(cfg[k], bool) else (v.lower() == "true" if isinstance(cfg.get(k), bool) else v)
    seed_everything(cfg["seed"])
    rng = random.Random(cfg["seed"])
    out_dir = ROOT / "ckpt" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a run
    (out_dir / "config.json").write_text(json.dumps({**cfg, "config_hash": config_hash(cfg)}, indent=2))
    dev = torch.device("cuda")

    model = MuseTalk(MuseTalkConfig(decoder=cfg["decoder"], dtype="fp16"))
    model.unet.to(torch.bfloat16)
    model.vae.to(torch.bfloat16)
    if model.taesd is not None:
        model.taesd.to(torch.bfloat16)
    del model.whisper  # prompts are cached
    from peft import LoraConfig

    model.unet.add_adapter(LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], init_lora_weights="gaussian",
                                      target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    for p in model.unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    del model.vae.encoder  # latents are cached
    torch.cuda.empty_cache()
    if cfg["grad_checkpointing"]:
        model.unet.enable_gradient_checkpointing()
        model.vae.enable_gradient_checkpointing()
        # diffusers only checkpoints the decoder when module.training is True. The VAE decoder has no
        # dropout/batch-norm (GroupNorm only), so train() is numerically identical to eval() here.
        model.vae.decoder.train()
    model.unet.train()
    params = [p for p in model.unet.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    import bitsandbytes as bnb

    opt = bnb.optim.AdamW8bit(params, lr=cfg["lr"], betas=(cfg["beta1"], 0.999), weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg["warmup_steps"]) * 0.5 * (1 + math.cos(math.pi * min(s, cfg["max_steps"]) / cfg["max_steps"])))

    cache = torch.load(ROOT / "cache" / f"{cfg['cache']}.pt", weights_only=False)
    data = IdentityData(cache, dev, cfg["ref_topk"])
    sync, vgg, pyramid = load_sync_and_vgg(dev, torch.bfloat16)
    n_tr = len(data.split["train"]["frame_idx"])
    log.info(f"trainable LoRA params: {n_train / 1e6:.2f} M | train frames {n_tr} | val frames "
             f"{len(data.split['val']['frame_idx'])} | VRAM after setup {torch.cuda.memory_allocated() / 2**20:.0f} MiB")

    hist, best, t0 = [], None, time.time()
    torch.cuda.reset_peak_memory_stats()
    val = evaluate_val(model, data, cfg, sync, cfg["decoder"])
    hist.append({"step": 0, **val})
    log.info(f"step 0 (pretrained) val: {val}")
    K = cfg["k_frames"]
    for step in range(1, cfg["max_steps"] + 1):
        agg = {"l1": 0.0, "vgg": 0.0, "sync": 0.0}
        for _ in range(cfg["grad_accum"]):
            s = rng.randrange(0, n_tr - 16)
            win = np.arange(s, s + 16)
            l = rng.randrange(0, 16 - K + 1)
            idx = win[l: l + K]
            gt16 = data.gt("train", win)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, p = data.inputs("train", idx, rng)
                out = model.unet(z, model.timesteps, encoder_hidden_states=model.pe(p.to(torch.bfloat16))).sample
                pred = decode(model, out, cfg["decoder"]).float()
                gt = gt16[l: l + K]
                l1 = torch.abs(pred - gt).mean()
                loss = cfg["w_l1"] * l1
                if cfg["w_vgg"] > 0:
                    lv = vgg_loss(vgg, pyramid, pred, gt)
                    loss = loss + cfg["w_vgg"] * lv
                    agg["vgg"] += float(lv)
                if cfg["w_sync"] > 0:
                    frames16 = torch.cat([gt16[:l], pred, gt16[l + K:]])[None]
                    cos = sync_cos(sync, frames16.to(torch.bfloat16), data.mel_window("train", s).to(torch.bfloat16))
                    # BCE(cos, target=1) == -log(cos); written out because BCE is autocast-unsafe.
                    ls = -torch.log(cos.float()).clamp(max=100.0).mean()
                    loss = loss + cfg["w_sync"] * ls
                    agg["sync"] += float(ls)
            (loss / cfg["grad_accum"]).backward()
            agg["l1"] += float(l1)
        torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        rec_tr = {"step": step, "lr": sched.get_last_lr()[0], **{k: v / cfg["grad_accum"] for k, v in agg.items()}}
        with open(out_dir / "train_log.jsonl", "a") as f:  # every step, machine-readable (plots)
            f.write(json.dumps(rec_tr) + "\n")
        if step % cfg["log_every"] == 0:
            el = time.time() - t0
            log.info(f"step {step} " + " ".join(f"{k}={v / cfg['grad_accum']:.4f}" for k, v in agg.items())
                     + f" lr={sched.get_last_lr()[0]:.2e} {el / step:.2f}s/step peak={torch.cuda.max_memory_allocated() / 2**20:.0f}MiB")
        if step % cfg["val_every"] == 0 or step == cfg["max_steps"]:
            val = evaluate_val(model, data, cfg, sync, cfg["decoder"])
            score = val["val_l1_lower"] - cfg["val_sync_weight"] * val["val_sync_cos"]
            rec = {"step": step, **val, "score": score, "elapsed_s": time.time() - t0}
            hist.append(rec)
            from peft.utils import get_peft_model_state_dict

            torch.save(get_peft_model_state_dict(model.unet), out_dir / f"lora_step{step}.pt")
            if best is None or score < best["score"]:
                best = rec
                torch.save(get_peft_model_state_dict(model.unet), out_dir / "lora_best.pt")
            log.info(f"step {step} val: {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()})}")
            (out_dir / "history.json").write_text(json.dumps(hist, indent=2))
    wall = time.time() - t0
    summary = {"run_id": args.run_id, "best": best, "wall_s": wall, "gpu_hours": wall / 3600,
               "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20, "trainable_params": n_train,
               "train_frames": n_tr, "train_seconds": n_tr / 25, "val_frames": len(data.split["val"]["frame_idx"]),
               "samples_seen": cfg["max_steps"] * cfg["grad_accum"] * K}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info(f"done: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
