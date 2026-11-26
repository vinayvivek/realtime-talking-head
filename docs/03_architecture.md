# Architecture

## 1. System overview

```
                 ┌──────────────────── OFFLINE (once per identity) ─────────────────────┐
 identity.mp4 ──►│ ffmpeg: CFR 25 fps, 16 kHz mono, rotate fix                           │
                 │   → face detect + landmarks (face_alignment) → bbox per frame         │
                 │   → idle segment detection (silence + closed mouth)                   │
                 │   → split: train | val | test (contiguous time blocks, no overlap)    │
                 │   → avatar bank: base frames, 256² crops, VAE latents, blend masks    │──► avatar/<id>/
                 │   → training cache: crop latents + Whisper features per frame         │──► cache/<id>/
                 └───────────────────────────────────────────────────────────────────────┘
                                   │                                    │
                                   ▼                                    ▼
                         ┌─────────────────┐                ┌────────────────────────┐
                         │  LoRA fine-tune │──► ckpt/ ────► │  Generator (MuseTalk   │
                         │  (E4)           │                │  UNet ± LoRA, VAE/TAESD)│
                         └─────────────────┘                └───────────┬────────────┘
                                                                        │
  ┌──────────────────────────────── RUNTIME (streaming) ────────────────┼──────────────┐
  │ audio chunks (≤500 ms, 16 kHz PCM)                                  │              │
  │   → ring buffer → Whisper-tiny features (rolling window + lookahead)│              │
  │   → VAD per 40 ms frame ──speech──► batch of B frames ─────────────►┤              │
  │                         └─silence─► idle frame (no inference)       │              │
  │   → base frame i from idle loop (ping-pong) ◄────── same index ─────┘              │
  │   → paste 256² face into ≥512 frame (feathered mask) → crossfade at boundaries     │
  │   → frame queue → WebSocket (JPEG) / file writer (NVENC) + latency probes          │
  └─────────────────────────────────────────────────────────────────────────────────────┘
```

**Key design decision: the idle state is free and seamless.**
- Base frames for generation come from the identity video's idle segment, played in a ping-pong loop with natural blinks and head sway.
- During speech, the model inpaints only the lower face onto idle frame *i*.
- During silence, idle frame *i* is shown untouched.
- So switching between speech and silence changes only the mouth region, and a 3–4 frame crossfade on the mask hides the switch.

## 2. Streaming data flow and latency budget

```
t=0  first chunk arrives (C ms of audio)
     + lookahead L (Whisper context to the right of the current frame; MuseTalk uses ±2 frames ≈ 80 ms)
     + feature extraction  (Whisper-tiny encoder, GPU)
     + UNet step + decode for first batch B
     + paste/encode
     = TTFF (measured, p50/p95 over ≥20 runs)
Sustained FPS = frames emitted / wall-clock after the first frame; real-time ⇔ ≥ 25 fps.
```

`C` (chunk size: 100/200/500 ms) and `B` (batch size: 1/4/8) are swept in E3. They trade TTFF against throughput.

## 3. Directory structure

```
talking-head/
├── README.md                    # setup, env vars, single run command
├── Makefile                     # make setup | data | train | eval | stream | demo
├── pyproject.toml / uv.lock     # pinned deps (main env)
├── configs/                     # YAML: data, model, train_lora, stream, eval
├── src/talkinghead/
│   ├── data/                    # ingest.py (ffmpeg), faces.py, split.py, idle.py, cache.py
│   ├── models/                  # musetalk_wrapper.py, lora.py, decoders.py (vae|taesd)
│   ├── train/                   # dataset.py, losses.py (L1, VGG, sync), train_lora.py
│   ├── infer/                   # offline.py, blend.py
│   ├── stream/                  # audio_buffer.py, vad.py, engine.py, server.py (FastAPI WS)
│   ├── eval/                    # sync_lse.py, identity.py, recon.py, temporal.py, bench.py
│   └── utils/                   # logging, timing, seeding, config, exp_log.py
├── third_party/                 # MuseTalk (pinned commit), syncnet_python (separate env)
├── scripts/                     # one-off: download_weights.sh, make_variants.py
├── experiments/log.csv          # one row per run: id, config hash, metrics, GPU-h, notes
├── data/raw/                    # candidate's media (git-ignored)
├── outputs/                     # generated clips (final ones committed / released)
└── docs/                        # these docs + writeup.md (≤2 pages)
```

## 4. Dependencies (to be pinned in E0)

- **Main env:** Python 3.10, PyTorch cu121, diffusers, transformers (Whisper), peft (LoRA), bitsandbytes (8-bit Adam), face_alignment (replaces mmpose/mmcv, MuseTalk #409), opencv, ffmpeg (NVENC), soundfile/librosa, webrtcvad or silero-vad, fastapi/uvicorn, lpips, scikit-image, insightface + onnxruntime-gpu, pyyaml, rich logging.
- **Eval env (isolated):** syncnet_python and its old dependencies, used only for LSE.
- **Weights:** MuseTalk 1.5, sd-vae-ft-mse, whisper-tiny, face-parse-bisenet, TAESD, ArcFace buffalo_l, SyncNet (v2). LatentSync's stable SyncNet is used only as a training loss.

## 5. Reproducibility and engineering

- Every run writes a frozen config copy, git commit, seed, dataset manifest hash, wall-clock and GPU-hours, peak VRAM, and metrics to `experiments/log.csv`.
- Checkpoints are never overwritten (`ckpt/<exp_id>/`).
- Structured JSON logging. No secrets are needed for the core pipeline; any optional API key goes in `.env` only.
- Errors handled explicitly:
  - no face / multiple faces in a frame → interpolate the bbox, warn
  - VFR phone video → force CFR
  - OOM → automatic batch back-off in the stream engine
  - audio sample-rate mismatch → resample
