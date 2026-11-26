# Experiment Plan, Fine-tuning Strategy, Evaluation, Schedule, Risks

## 1. Data protocol (fixed before any experiment)

| Set | Source | Use |
|---|---|---|
| `train` | identity video, speaking portion minus the last ~20 s | LoRA fine-tuning |
| `val` | ~10 s block between train and test (contiguous) | early stopping and LR selection |
| `test-recon` | last ~20 s of identity video (held out, has ground truth) | PSNR/SSIM/LPIPS + LSE + ID |
| `test-30s` | separate 30 s speech clip (no ground truth video) | **headline** LSE + ID; the deliverable clip |
| `idle` | ~10 s silent segment of the identity video | idle bank and base frames (never a training target) |

- Splits are contiguous time blocks, because random frame splits leak near-duplicate frames.
- The manifest (frame ranges, hashes) lives at `data/manifest.json`.

## 2. Progressive experiments

Rule: change one variable at a time; every row goes to `experiments/log.csv`. The "best so far" config carries forward.

| ID | Objective | Hypothesis / variable | Pass criterion |
|---|---|---|---|
| **E0** Data and env | validate inputs and stack | audio duration, sample rate, channels, peak/RMS, SNR estimate; video fps (VFR?), rotation, resolution, face-detect rate, bbox jitter; GPU smoke test | 100% face-detect after interpolation; CFR 25 fps; env reproducible |
| **E0.5** Metric sanity | trust the metrics before using them | LSE on GT `test-recon` (upper reference) vs the same video with audio shifted ±0.5 s (negative control); ArcFace GT-vs-GT | GT ≫ shifted on LSE-C; ID(GT) ≈ ceiling |
| **E1** Baseline | first valid output | MuseTalk 1.5 pretrained, default `bbox_shift`, full SD-VAE, fp16, offline | 30 s clip ≥512²; record LSE-C/D, ID, FPS, VRAM |
| **E2a** Preprocessing: audio | does cleaner audio help sync? | loudness normalisation (−23 LUFS) vs none; then denoise (DeepFilterNet/noisereduce) vs none | Δ LSE-C beyond run-to-run noise |
| **E2b** Preprocessing: crop | MuseTalk is sensitive to the crop | `bbox_shift` / extra margin sweep (3 values) | best LSE with no chin artefacts |
| **E2c** Preprocessing: blend | seam quality at 512 | face-parse mask mode (jaw vs raw), feather width | fewer visible seams (qualitative + temporal metric) |
| **E2d** Base frames | idle-loop vs full-video base frames | idle segment (seamless idle) vs full video | sync not worse; idle transition natural |
| **E3a** Model comparison | bracket the quality/speed trade-off | Wav2Lip vs MuseTalk 1.5 on `test-30s` | table: LSE, ID, sharpness, FPS |
| **E3b** Speed configuration | reach real time on 6 GB | SD-VAE vs TAESD decoder; batch 1/4/8; `torch.compile`; chunk 100/200/500 ms | sustained ≥25 fps with smallest quality loss; TTFF reported |
| **E4a** LoRA, L1+VGG | identity texture | LoRA rank 16 on UNet attention, L1 + 0.01 VGG | ID ↑, LPIPS ↓ on `test-recon`, LSE not worse |
| **E4b** + SyncNet loss | prevent or recover sync drift (MuseTalk #252) | add 0.05 sync loss | LSE-C ↑ vs E4a |
| **E4c** (optional) | rank/LR or mouth-GAN | one ablation chosen from E4a/b evidence | only if time allows |
| **E4d** (conditional) | TAESD quality gap | distil TAESD decoder on the identity's crops (teacher: SD-VAE) | only if E3b shows TAESD is needed and loses quality |
| **E5** Robustness | generalisation | on own audio: added noise (SNR 20/10 dB), 8 kHz telephone band, inserted 1–2 s silences, ±15% time-stretch (signal processing of the candidate's own recording, not synthesis); per-frame ID variance; temporal flicker | report degradation curves + failure cases |
| **E6** Final | select and freeze | best of E2–E4 under real-time constraint; final offline clip + stream benchmark | full table; before/after video |

Each experiment's entry in `docs/experiments.md` records: objective, hypothesis, config, variable changed, dataset version, results, comparison, conclusion, and next step.

## 3. Fine-tuning strategy (E4)

- **Why fine-tune at all:**
  - Generic MuseTalk is trained on HDTF/VFHQ, and the paper documents loss of lip colour, teeth and moustache detail.
  - A person-specific adapter is the cheapest way to fix identity texture.
  - It is exactly what Tavus's Phoenix does with per-face background tuning.
- **Feasibility on 6 GB:** the memory budget comes from estimates and will be measured in E4 setup.
  - The frozen UNet in fp16 is ~1.7 GB.
  - LoRA parameters are tens of MB.
  - 32×32×8 latent inputs are tiny.
  - The VAE decode used for pixel losses is the heavy part. Mitigate with gradient checkpointing, a 256² mouth-region loss, and 4–8 frames per step.
  - Full fine-tuning (~13.6 GB estimated for fp32 weights + gradients + AdamW) is infeasible.
- **Data:** ~1.5–2.5k training frames at 25 fps. Augmentation:
  - colour jitter (small)
  - ±2 px crop jitter
  - Whisper feature dropout (light)
  - No flips, since they would mirror the face asymmetrically.
- **Training configuration:**
  - Loss: L1 (pixel) + 0.01 VGG19 perceptual, then + 0.05 SyncNet (frozen).
  - Optimiser: AdamW (8-bit), LR 1e-4 for LoRA, cosine schedule, 100-step warm-up.
  - Effective batch 8 via gradient accumulation.
  - Precision: bf16 autocast.
  - ~2–4k steps, capped at about 2 GPU-hours.
- **Overfitting control:**
  - Watch validation loss and validation LSE every 250 steps; keep the best checkpoint by a composite of val LPIPS and LSE-C.
  - LoRA rank is the capacity knob.
  - Final comparison runs on `test-30s`, which is never seen during training.
- **Reported:** config YAML, data size (frames and seconds), GPU-hours (wall-clock × 1 GPU), peak VRAM, and the curves.

## 4. Evaluation metrics

| Metric | Measures | Where valid | Limitation |
|---|---|---|---|
| LSE-D ↓ / LSE-C ↑ (SyncNet) | audio-visual sync | any clip | SyncNet is trained on 224p BBC data. It rewards exaggerated mouth motion and is insensitive to texture. Report it next to the GT reference value |
| ArcFace cosine ↑ | identity preservation (vs mean embedding of train frames) | any clip | Biased toward the base frame (our pipeline only changes the lower face, so it is near-saturated); report the mouth-region drop |
| PSNR / SSIM ↑, LPIPS ↓ | reconstruction fidelity | `test-recon` only (has GT) | Penalises plausible-but-different mouth shapes; mouth-crop variant reported too |
| Temporal flicker (tLPIPS between consecutive frames vs GT's) | jitter | any clip | Confounded by real motion; compared against GT |
| Mouth openness during silence | idle naturalness | silence spans | Proxy only; paired with visual review |
| TTFF (p50/p95), sustained FPS, RTF, peak VRAM | latency/throughput | stream bench | Laptop thermals: report the warm-up and steady state separately |
| Qualitative checklist | seams, teeth, blur, jitter, lip colour, idle transitions | all | Subjective, so frame grabs are attached |

FID/FVD are not used: there are too few samples for a meaningful distribution estimate, and the document doesn't ask for them.

## 5. Five-day schedule

| Day | Work | Exit gate |
|---|---|---|
| 1 | env + weights; E0/E0.5; E1 baseline (offline 30 s clip) | baseline clip + first metrics row |
| 2 | E2a–d preprocessing; E3a Wav2Lip comparison; E3b speed; streaming engine v1 | stream runs; TTFF/FPS measured |
| 3 | E4a/E4b LoRA fine-tuning; before/after; idle state polish; E6 first pass | fine-tuned vs pretrained table |
| 4 | E5 robustness; bug fixes; WebSocket demo client | failure cases documented |
| 5 | README/single command, write-up ≤2 pages (incl. 3 months / 8 GPUs answer), demo video, third-party list | clean clone → `make run` works |

## 6. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| <25 fps on a 55 W laptop 4050 (4090 ≈ 72 fps in LiveTalking; our card is much weaker) | **high** | TAESD decoder, fp16, batch tuning, torch.compile, TensorRT as a stretch. If still short, report honest FPS and RTF and explain the gap |
| OOM during LoRA training with pixel/sync losses | medium | cached latents, checkpointing, fewer frames, mouth-crop losses, close desktop apps |
| Sync drift after fine-tuning (MuseTalk #252) | medium | SyncNet loss (E4b), low LR, early stopping on val LSE |
| 1–2 min video is too little data → overfitting | medium | LoRA, augmentation, held-out validation |
| mmcv/mmpose install breakage | high | swap for face_alignment (preprocessing only) |
| syncnet_python dependency conflicts | medium | separate venv |
| Phone video is VFR or rotated | high | ffmpeg CFR resample, honour rotation metadata in E0 |
| ArcFace weights licence | — | disclosed; evaluation-only |

## 7. Repository and environment assessment

- **Repository:** the assignment folder contained only the `.docx`; there is no existing code to reuse. `~/Downloads/CLAUDE.md` describes an unrelated voice-AI platform and is not part of this submission. Its WebSocket and streaming patterns inform the design, but no code is copied.
- **Hardware:**
  - RTX 4050 Laptop, sm_89, 6 GB VRAM (≈5.3 GB free with the desktop running), 55 W.
  - 16 CPU threads, 31 GB RAM, 1.1 TB free disk.
- **Software:**
  - Driver 12.7 (cu121 wheels OK). System nvcc is 11.8, which is only relevant if we compile extensions; we avoid that.
  - Python 3.10/3.11/3.12 and uv available.
  - ffmpeg with NVENC.
  - Docker available but not needed.
