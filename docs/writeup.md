# Real-time talking head from one identity video: write-up

**Vinay Kumar · J&W Nexus take-home, Track B (Tavus) · code: github.com/vinayvivek/realtime-talking-head**

**Result:** a person-specific, real-time lip-sync pipeline on a **6 GB laptop GPU** (RTX 4050 Laptop, 55 W).
- **Fine-tuning:** a LoRA trained on 80 s of my video (**0.61 GPU-h**) raises lip-sync LSE-C from 2.94 to **4.84** (real video 5.02) and identity from 0.848 to **0.930** on unseen clips.
- **Streaming:** 100 ms audio chunks; **25 fps sustained, TTFF 183 ms, speech→frame 208 ms p50 / 279 ms p95**.

## Architecture

- **Offline, once per identity:**
  - A phone video is converted to a 720² canvas at 25 fps, with the measured 120 ms audio-latency correction applied.
  - FAN-68 landmarks give the MuseTalk crop.
  - A curated, contiguous idle segment is played as a ping-pong loop.
  - Precomputed per frame: latents and face-parsing blend masks.
  - The LoRA is fine-tuned, then merged into the UNet (zero inference cost).
- **Runtime:**
  - Audio arrives in chunks of 500 ms or less, into a rolling Whisper-tiny window (120 ms lookahead).
  - VAD runs per 40 ms frame.
  - **Speech:** MuseTalk 1.5 UNet (single step) → TAESD decoder → the 256² face is pasted into the 720² frame.
  - **Silence:** the real idle frame is shown, with no inference.
  - Frames go out as JPEG over a WebSocket to a browser client (mic or file).
- **Engineering:** an experiment registry (hypothesis, args, decision) and a hash-pinned dataset manifest; every number traces to a logged run.

## Key decisions (each from a measured experiment)

| Decision | Evidence |
|---|---|
| **Validate the metric before trusting it** | LSE-C: real video 5.0, mismatched audio 0.36. The check also found a **fixed −3 frame (120 ms) phone A/V offset** in 12/12 windows, now corrected at ingest; uncorrected, fine-tuning would have learned the lag. |
| **MuseTalk 1.5 as the base** | The only candidate that fits 6 GB, has training code, single-step inference and a permissive licence. LatentSync needs ≥ 8 GB just for inference; Ditto cannot adapt identity. |
| **TAESD decoder** | The SD-VAE decoder took 47 of 61 ms/frame. TAESD: 13.7 → **33.8 fps** offline, with no measurable change in LSE/ID/LPIPS (paired windows). |
| **LoRA through TAESD, idle-bank references** | SD-VAE back-prop ran out of memory at K=4 frames (0.94 frames/s at K=2) vs TAESD 8.3 frames/s at 3.6 GB. References drawn from the idle bank match the inference distribution. |
| **Lowest lookahead (120 ms)** | 120 → 320 ms changed streamed LSE-C by ≤ 0.08 (within noise) and added 200 ms of latency. |
| **Real footage in pauses** | Generating through silence removes a 5.7× texture pop (→ 1.65×), but in a live A/B the sharper real mouth looked better; kept as `--idle-mode` option. |

## Fine-tuning evidence

Test clips: 30 s scripted, 71 s unscripted, both unseen. The eval network (SyncNet v2) differs from the training sync loss (LatentSync SyncNet).

| | Pretrained | **LoRA** | Real |
|---|---|---|---|
| LSE-C ↑ 30 s / 71 s | 2.94 / 3.68 | **4.84 / 5.93** | 5.02 / 6.01 |
| LSE-D ↓ 30 s / 71 s | 9.93 / 10.11 | **8.44 / 8.37** | 7.91 / 8.15 |
| ArcFace ↑ | 0.848 | **0.930** | 0.954 |
| LPIPS mouth ↓ / PSNR ↑ | 0.369 / 32.5 | **0.294 / 34.9** | — |

- **All 10 of 10** 10 s windows improve: ΔLSE-C +2.27 ± 0.27 on the 71 s clip.
- **Training:** LoRA rank 16 on attention q/k/v/out (2.99 M params). Losses: L1 + 0.01·VGG + 0.05·SyncNet. 1,500 steps × 16 frames, AdamW-8bit, lr 1e-4 with cosine decay. Data: 1,990 frames (79.6 s). Held-out val L1 −48%, no overfitting.
- **Visible change:** the pretrained model erased my moustache; the LoRA model restores it.

## Measured cost and latency (RTX 4050 Laptop)

| | Value |
|---|---|
| Training | 0.61 GPU-h, peak 3.6 GB |
| Offline render | 34 fps (UNet 11.4 + TAESD 4.9 ms/frame) |
| Streaming GPU | 29.5 ms per frame (73% of the 40 ms budget), 1.9 GB |
| Streamed sync | LSE-C 4.55 (offline 4.84) |

**Speech→frame latency budget (208 ms p50):** chunk buffering ≈ 50 ms + lookahead 120 ms + queueing and compute ≈ 40 ms. Over the WebSocket the numbers are unchanged (TTFF 184 ms, LSE-C 4.61).

## What didn't work

- **SD-VAE as the training decoder:** out of memory, or 9× slower.
- **Extra lookahead:** no sync gain.
- **Crossfades and pause-bridging** to hide the idle texture pop: they only spread it out.
- **Generate-through-silence:** metric-best, but lost the live A/B. My texture metric captured only part of "natural".
- **Applying the pretrained model's +2-frame A/V delay to the LoRA model:** it overshot to +2. The LoRA, trained on corrected audio, was natively aligned, so the delay is a per-model calibration.
- **Testing lessons:**
  - My first browser client opened two WebSockets, interleaving idle and live frames. Found in my manual test, missed by a scripted client that re-implemented the protocol; now covered by a headless-Chrome test with a fake microphone.
  - Two GPU driver faults (Xid 31/154) cost two reboots; mitigated with one GPU job at a time, timeouts and telemetry.

## With 3 months and 8 GPUs: production quality under 600 ms end to end

**Target budget**, from end of user speech to avatar mouth movement, with the stages overlapped and streamed:

| Stage | Budget |
|---|---|
| End-of-turn detection | ~80–120 ms (small turn-taking model, as Sparrow does, instead of a fixed VAD timeout) |
| LLM time-to-first-token | ~150–200 ms (small or distilled model, prompt caching, speculative decoding) |
| TTS first audio | ~80–100 ms (streaming TTS) |
| **Avatar first frame** | **~80–100 ms** |
| WebRTC network and jitter buffer | ~60–80 ms |
| **Total** | **≈ 450–600 ms** |

**My avatar work cuts latency** in two ways:
- A **causal streaming audio encoder**, distilled from Whisper features, removes the 120 ms lookahead that bidirectional Whisper forces (and the 4–7% streaming sync loss).
- Driving the renderer from **TTS output** (or its acoustic latents) removes the need to re-encode audio.

**Month 1: data and base model** (6 GPUs training, 2 GPUs evaluation):
- Curate a few hundred hours of consented, licensed talking-head video at ≥ 512 px. Apply my E0/E0.5 checks automatically: A/V offset, face-track QC, SyncNet filtering.
- Train a **512-px single-step generator** with a temporal module (against jitter), or a motion-space generator plus fast renderer (the Phoenix/Ditto pattern) if head motion and expressions are in scope.
- Distil the causal audio encoder.
- Build an eval harness in CI: LSE-C/D, ArcFace, FVD, latency, and a weekly blinded human A/B. Today's lesson: metrics alone missed what users prefer.

**Month 2: identity adaptation and behaviour:**
- **Automated per-identity onboarding:** 2-min video → QC → LoRA plus a distilled per-identity decoder (E4d) in about 15 min on 1 GPU, with an automatic before/after report like mine.
- Listening and idle behaviour (blinks, head motion, backchannels) driven by conversation state.
- Streaming over WebRTC (LiveKit or aiortc) with A/V sync held within +45/−125 ms.

**Month 3: production:**
- TensorRT/FP8, CUDA graphs, multi-session batching per GPU.
- Autoscaling.
- SLO monitoring (p95 TTFF and latency, drift).
- Load and soak tests (including driver-fault recovery).
- Consent and likeness safeguards, and output watermarking.

**Exit criteria:**
- p95 end-to-end < 600 ms at target concurrency
- LSE-C ≥ 95% of real video
- ID ≥ 0.93
- blinded preference ≥ parity with the reference vendor
