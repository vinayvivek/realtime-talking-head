# Experiment Report (running log)

Raw rows: `experiments/log.csv`. Full configs and metrics: `experiments/runs/<id>.json`. Renders:
`outputs/experiments/<id>/`. Hardware for all runs: RTX 4050 Laptop (6 GB, 55 W), fp16 unless stated.

**Evaluation protocol (fixed for every row):**
- **test_a** = speech30 13.0–43.0 s (30.0 s, the deliverable). **test_b** = free_talk 0–71.25 s (unscripted). Neither was seen in training.
- **LSE-D / LSE-C:** SyncNet v2, Wav2Lip protocol, ±15-frame search. Reported on the full clip and on non-overlapping 10 s windows (3 + 7). Experiments are compared **pairwise on identical windows**.
- **Offset:** the frame shift SyncNet chooses. LSE ignores it (it takes the best shift), so it is reported separately.
- **ArcFace cosine** against the mean embedding of the identity *train* split.
- **PSNR / SSIM / LPIPS:** only on `test_a_recon` (the test take's own frames as base, closed-mouth reference from its silent lead-in, so no ground-truth mouth leaks into the input).

---

## E0 — Data and environment validation

| Check | Result |
|---|---|
| Takes | identity 117.1 s, speech30 44.3 s, free_talk 71.3 s; HEVC 1080×1920 portrait (rotation flag); 30.12 fps CFR (0 off-grid packets); AAC 48 kHz |
| Audio | peaks −3 dB (no clipping); speech/idle segmentation via silencedetect (−40 dB, 0.5 s) |
| Canonicalisation | fixed square crop per take (face centred at 42%) → 720×720, 25 fps; frame counts exactly duration×25 |
| Face tracking (FAN-68) | **100% detection** on 5,818 frames; face ≈ 314–339 px wide (256 crop is a downscale) |
| Crop-box jitter | raw y1 ≈ 5.2 px/frame, **by design**: MuseTalk places the box top symmetrically about the nose relative to the chin, so it moves with the jaw. Smoothed (σ=1 frame) for base frames |
| Stack | torch 2.4.1+cu121; free VRAM 4.6 GB; MuseTalk (UNet+VAE+Whisper) 1.8 GB resident |

**Micro-benchmark** (batch 16, fp16, real crops):

| Stage | ms/frame | Note |
|---|---|---|
| UNet (single step) | 12.1 | |
| SD-VAE decode | **48.2** | round-trip PSNR 31.4 dB |
| TAESD decode | **4.8** | round-trip PSNR 28.9 dB (−2.5 dB) |

⇒ On this GPU the stock pipeline is **limited by the decoder, not the UNet**. This motivates E3b (TAESD) and E4d (identity-specific TAESD distillation).

## E0.5 — Metric sanity check (and a data bug it found)

**Objective:** confirm LSE behaves correctly on real footage before trusting it on generated video.

**Hypotheses:**
1. Ground truth gives high LSE-C at offset 0.
2. A +400 ms audio shift moves the *offset* by +10 frames but leaves LSE-C unchanged, because LSE takes the best shift.
3. Mismatched audio collapses LSE-C.

| Clip | LSE-D | LSE-C | Offset |
|---|---|---|---|
| GT test_a (raw audio) | 7.92 | 5.03 | **−3** |
| GT, audio +400 ms | 7.91 | 5.03 | +7 (Δ = +10 ✓) |
| GT, mismatched audio | 14.97 | 0.36 ✓ | — |

**Finding: 12/12 windows across all three takes give offset −3 frames.** That's a fixed **~120 ms phone audio latency** (audio lags video).
- Without a fix, fine-tuning on this video would teach the model a 120 ms lag. LSE-D/C would not show it.
- **Fix:** advance the audio by 120 ms at ingest (`audio_advance_s: 0.12`).
- **Re-check:** offset 0 on 4/4 windows.

**Ground-truth reference row (`GT`)**, after the correction:

| Split | LSE-D | LSE-C | 10 s windows LSE-C | ArcFace |
|---|---|---|---|---|
| test_a | 7.91 | 5.02 | 5.23 ± 1.04 (n=3) | 0.954 |
| test_b | 8.15 | 6.01 | 5.82 ± 0.84 (n=7) | 0.952 |

The window-to-window spread (±1 LSE-C even on real video) is why single-number comparisons are not trusted. Improvements are claimed only from paired window deltas.

## E1 — Baseline: pretrained MuseTalk 1.5, upstream configuration

**Config:** SD-VAE decoder, fp16, batch 16, upstream crop rule and `jaw` blend (blur 0.05), avatar = idle bank (`idle` = identity 2–17 s ∪ 109.5–116.5 s), reference = base frame.

| Split | LSE-D | LSE-C | LSE-C (10 s windows) | Offset | ArcFace |
|---|---|---|---|---|---|
| test_a | 10.18 | 2.70 | 2.76 ± 0.43 | −2 | 0.847 |
| test_b | 10.22 | 3.61 | 3.46 ± 0.39 | −2 | 0.833 |
| *GT test_a / test_b* | *7.91 / 8.15* | *5.02 / 6.01* | | *0* | *0.954 / 0.952* |

- **Reconstruction (test_a_recon):** PSNR 32.6 dB, SSIM 0.950, LPIPS 0.067 (full canvas) / **0.367 (mouth crop)**.
- **Speed (offline renderer, idle GPU):** UNet 11.7 + SD-VAE decode **47.2** + compose 11.7 + write 1.8 ms/frame → **13.7 fps**; peak 3.9 GB.

**Identity control.** Is the ArcFace drop caused by the generator or by the base frames?

| Video | ArcFace |
|---|---|
| GT speaking frames | 0.954 |
| Raw idle base frames (`idle`), no generation | 0.931 |
| Raw idle base frames (`idle_curated`), no generation | 0.936 |
| E1 generated | 0.847 |

⇒ The base frames cost ≈0.02. **The generator costs ≈0.085** (beard and lip texture lost, MuseTalk's documented weakness). This is the fine-tuning target.

**Observed defects:**
1. The `idle` avatar concatenates two non-contiguous segments, causing a **12.8 px landmark jump** at the junction every loop. Natural speech motion peaks at 11.9 px.
2. The idle segment includes an upward glance (t ≈ 5.8–7.2 s).
3. The model's mouth leads the audio by 2 frames (offset −2).

## Re-ordering note (E3b before E2)

E0 showed the SD-VAE decoder alone caps throughput at ~20 fps (48 ms/frame), so a real-time deployment **must** use TAESD. The trainer measurements below confirmed TAESD is also the only practical training decoder on 6 GB. The decoder decision is therefore forced by measurements, and E3b runs before E2. Each E2 variable is then tested against the TAESD pipeline (best-so-far carries forward).

**LoRA training memory/speed probe** (5–20 steps, peak VRAM of ~5.0 GB usable):

| Pixel-loss decoder | K frames back-propagated | Losses | Peak | Throughput |
|---|---|---|---|---|
| SD-VAE | 4 | L1 | OOM | — |
| SD-VAE | 2 | L1+VGG+sync | 4.1 GB | 0.94 frames/s |
| TAESD | 4 | L1+VGG+sync | 3.7 GB | **8.3 frames/s** |
| TAESD | 8 | L1+VGG+sync | 4.4 GB | 10.7 frames/s |

Two bugs were found and fixed along the way:
- diffusers only checkpoints the VAE decoder in `.train()` mode.
- BCE is autocast-unsafe; it was replaced by the exactly equivalent −log(cos), with a unit test.

**Engineering note:** a region-limited compositor (`Avatar.compose_fast`) matches the upstream-equivalent paste to within 1 grey level and is **7.9× faster** (12.4 → 1.6 ms/frame). Used in streaming.

## Incident — GPU fault during E3b (2026-11-26 17:41)

- **What happened:** the kernel log shows `NVRM: Xid 31` (MMU fault on copy engine CE2_PBDMA0, FAULT_PDE read) for the E3b process, then `Xid 154: GPU recovery action ... Node Reboot Required`. CUDA initialisation fails for every process until reboot. The run died in the recon-avatar stage; E3b renders were discarded and will be rerun. No code or data was lost.
- **Likely contributing factor (unverified):** persistence mode was disabled on this hybrid-graphics laptop, so the dGPU can power-manage between bursts.
- **Mitigation:** after reboot, enable persistence mode (`sudo nvidia-smi -pm 1`) and run one GPU job at a time. If the fault recurs, it will be logged here with timing.

## E3b — TAESD decoder (accepted)

| | E1 (SD-VAE) | E3b (TAESD) | Paired Δ over 10 s windows |
|---|---|---|---|
| Offline FPS | 13.7 | **33.8** | — |
| Decode ms/frame | 47.2 | 4.9 | — |
| LSE-C test_a / test_b | 2.70 / 3.61 | 2.75 / 3.63 | +0.05 ± 0.14 / +0.07 ± 0.13 (within noise) |
| LSE-D test_b | 10.22 | 10.08 | −0.15 ± 0.08 (7/7 windows better) |
| ArcFace test_a | 0.847 | 0.845 | — |
| LPIPS mouth (recon) | 0.367 | 0.371 | +0.004 |

**Decision:** the 2.5 dB decoder round-trip loss is invisible in every task metric, while speed improves 2.5×. TAESD is the pipeline decoder.

## E4a — Person-specific LoRA: training

![E4a training curves](figures/E4a_training.png)

| Item | Value |
|---|---|
| Trainable | LoRA rank 16 (α 16) on UNet attention q/k/v/out: **2.99 M params** (UNet ≈ 850 M frozen) |
| Data | identity train block **1,990 frames = 79.6 s** (dataset D2); val block 307 frames = 12.3 s (held out) |
| Losses | L1 + 0.01·VGG19 pyramid + 0.05·SyncNet(LatentSync, 16 frames), decoded with TAESD |
| Schedule | 1,500 steps × (4 accum × 4 frames) = 24 k frame-samples (≈ 12 epochs); AdamW-8bit, lr 1e-4, β1 0.5, 50-step warm-up, cosine |
| Cost | **0.61 GPU-hours** on RTX 4050 Laptop; peak **3.6 GB**; 1.43 s/step |
| Val lower-face L1 | 0.106 → **0.0546 (−48%)**, monotone, plateau after step ~750 |
| Val SyncNet cosine | 0.456 → **0.813**. Caveat: same network as the training sync loss, so optimistic by construction; the independent test is SyncNet v2 LSE on test_a/test_b |
| Selected checkpoint | step 1500 (best val composite; no late-stage degradation, so no early-stopping benefit) |

## E2 — Preprocessing / pipeline variables (each vs E3b, one variable at a time)

| ID | Variable | Hypothesis | Offset (a / b) | Paired ΔLSE-C (a; b) | ΔArcFace (a / b) | Other | Decision |
|---|---|---|---|---|---|---|---|
| E2a | `prompt_offset` 0 → 2 (delay mouth 80 ms) | offset −2 → 0; LSE unchanged | **0 / 0** (was −2 / −2) | −0.04 ± 0.16; −0.00 ± 0.26 | 0 / −0.001 | LPIPS-mouth 0.371 → 0.369 | **Accept** |
| E2c | idle loop `idle` → `idle_curated` | removes loop jump + gaze-up frames; sync unchanged | −2 / −2 | +0.15 ± 0.41; −0.09 ± 0.32 | +0.003 / +0.003 | max loop jump 12.8 → 4.4 px | **Accept** |

Both are confirmed: they remove a measured defect (an 80 ms timing error; a visible loop discontinuity) without a measurable cost.

**Why LSE does not move for E2a:** LSE-D/LSE-C are computed at the *best* of ±15 frame shifts, so a constant offset is invisible to them by design. The offset is therefore tracked as its own metric.

**Not run:**
- **E2b (blend feathering):** deferred; the seam is not visible at 720 px in E1–E3b frame grabs.
- **E2d (loudness normalisation):** not run. Whisper's log-mel is max-normalised per window, and all takes already sit at −25 to −27 dB mean / −3 dB peak, so no effect is expected. Recorded as a hypothesis, not a result.

**Accepted pipeline config** for the before/after: TAESD decoder + prompt_offset 2 + `idle_curated`.

**Per-model calibration note:** the prompt offset compensates a property of the *model*. The LoRA was trained on latency-corrected audio and may have learned correct timing by itself, so the fine-tuned model is evaluated at offset 0 and at offset 2, and the setting whose SyncNet offset is 0 is reported.

## E4 — Before / after fine-tuning (the core evidence)

Same pipeline for both (TAESD + curated idle loop). The only difference is the UNet weights: pretrained, or + person-specific LoRA merged at load (zero inference overhead). Test clips were never seen in training.

![results](figures/results.png)

| Metric | Split | BEFORE (E4.before, pretrained) | **AFTER (E4a.po0, LoRA)** | Real video (GT) | Paired Δ over windows |
|---|---|---|---|---|---|
| LSE-C ↑ | test_a (30 s) | 2.94 | **4.84** | 5.02 | +1.97 ± 1.50, **3/3** windows better |
| LSE-C ↑ | test_b (71 s, unscripted) | 3.68 | **5.93** | 6.01 | +2.27 ± 0.27, **7/7** windows better |
| LSE-D ↓ | test_a | 9.93 | **8.44** | 7.91 | −1.37 ± 1.28, 3/3 |
| LSE-D ↓ | test_b | 10.11 | **8.37** | 8.15 | −1.75 ± 0.43, 7/7 |
| A/V offset (frames) | a / b | 0 / 0 (with +2 delay) | **0 / 0** (no delay needed) | 0 / 0 | |
| ArcFace ↑ | test_a / test_b | 0.848 / 0.835 | **0.930 / 0.927** | 0.954 / 0.952 | idle-frame ceiling 0.936 |
| PSNR ↑ / SSIM ↑ | recon test_a | 32.47 / 0.950 | **34.90 / 0.957** | | |
| LPIPS ↓ full / mouth | recon test_a | 0.068 / 0.369 | **0.056 / 0.294** (−20% mouth) | | |
| Offline FPS | test_a | 34.2 | 34.0 | | LoRA merged → no cost |

**Reading the result:**
- **Sync** reaches 96–99% of the real-video LSE-C. The evaluation network (SyncNet v2) is independent of the training sync loss (LatentSync SyncNet: different architecture, weights and data), so this is not the model gaming its own loss.
- **Identity:** the generator's identity cost falls from 0.088 to 0.006 below the raw idle frames, i.e. the generator no longer measurably degrades identity.
- **Offset calibration:** the pretrained model needs a +2-frame delay; the LoRA model is natively at 0, because it was trained on latency-corrected audio. Applying +2 to it (E4a.po2) overshoots to +2, so it is rejected. The delay is a *per-model* calibration.

**Qualitative** (`figures/before_after_test_a_grid.jpg`, `outputs/compare/*_before_after.mp4`):
- **BEFORE:** the moustache disappears (upper lip renders clean-shaven) and the beard thins around the mouth, which is MuseTalk's documented weakness and explains the ArcFace drop.
- **AFTER:** moustache and beard texture are restored and lip colour is natural.
- **Remaining artefacts (both):** the mouth region is softer than real footage (256 px generation + TAESD decode), and teeth are less defined.

**Scope caveat:** this is a person-specific model (same speaker, session and lighting), which is the intended use and matches Tavus's per-face training. It does not measure cross-identity generalisation.

## Incident 2 — GPU fault during E3c scoring (2026-11-26 ~20:17–21:31)

- **What happened:** the SyncNet scoring subprocess (spawned by the sweep process, which still held a CUDA context) hung on the first clip: one CPU thread at 100% for 52 CPU-minutes, GPU idle. Killing it at 21:31:45 coincided with `NVRM: Xid 31` (MMU fault, engine CE2_PBDMA0, FAULT_PDE read), the **same signature** as incident 1, followed by `Xid 154: Node Reboot Required`.
- **Impact:** none on data. All 27 timing runs had completed; their medians were recovered from the log into `experiments/runs/E3c.json`, and the 9 streamed videos are on disk. LSE scoring is pending a reboot.
- **Pattern across both incidents:** both are copy-engine (host↔device DMA) MMU faults on this hybrid-graphics laptop with driver 565.77. Persistence mode did not prevent the second. Both occurred late in long processes that had created and freed several large GPU workloads; the second also had two processes holding CUDA contexts. The root cause is not verified.
- **Mitigations:**
  1. The sweep now saves timing before scoring.
  2. The SyncNet scorer runs with a per-call timeout.
  3. Scoring runs in its own process **after** the render process exits, so only one CUDA context is alive at a time.
  4. If it recurs, upgrade the NVIDIA driver (565 → 570+).

## E3c — Streaming: chunk size × lookahead (final model)

**Setup:**
- **Model:** final AFTER model (E4a LoRA + TAESD + curated idle loop, no extra delay).
- **Input:** test_a audio fed at **real-time pace** in chunks (speech starts at t=0, 1 s of tail silence).
- **Repeats:** 3 per config, reporting the median.
- **Quality check:** the first run's streamed video is scored with LSE (speech part).

**Metrics:**
- **Speech→frame latency** = emit time − end of the 40 ms of audio the frame depicts. This is buffering + lookahead + queueing + compute: what a viewer experiences.
- **TTFF** = first frame emitted − first chunk delivered.
- **Sustained FPS:** cannot exceed 25 by construction (audio arrives in real time).

![streaming](figures/E3c_streaming.png)

| Chunk | Lookahead | Speech→frame p50 / p95 | TTFF | FPS | GPU ms/frame | Peak VRAM | LSE-C | LSE-D | Offset |
|---|---|---|---|---|---|---|---|---|---|
| **100** | **120** | **208 / 279** | 183 | 25.2 | 29.5 | 1.9 GB | 4.55 | 8.36 | 0 |
| 100 | 200 | 287 / 359 | 282 | 25.3 | 29.5 | 1.9 GB | 4.62 | 8.32 | 0 |
| 100 | 320 | 408 / 479 | 383 | 25.4 | 29.5 | 1.9 GB | 4.59 | 8.39 | 0 |
| 200 | 120 | 282 / 391 | 81 | 25.2 | 21.4 | 2.0 GB | 4.54 | 8.43 | 0 |
| 200 | 200 | 363 / 471 | 318 | 25.4 | 21.5 | 2.0 GB | 4.57 | 8.36 | 0 |
| 200 | 320 | 482 / 591 | 281 | 25.4 | 21.4 | 2.0 GB | 4.62 | 8.34 | 0 |
| 500 | 120 | 525 / 741 | 170 | 25.5 | 21.3 | 2.1 GB | 4.51 | 8.42 | 0 |
| 500 | 200 | 606 / 821 | 154 | 25.5 | 21.3 | 2.1 GB | 4.54 | 8.42 | 0 |
| 500 | 320 | 725 / 941 | 104 | 25.3 | 21.5 | 2.1 GB | 4.64 | 8.35 | 0 |
| *offline (E4a.po0)* | | | | *34.0 (unthrottled)* | | | *4.84* | *8.44* | *0* |

**Findings:**
1. **Real time on a 6 GB laptop GPU:** every config sustains 25 fps. Smaller chunks cost more GPU per frame (29.5 vs 21.4 ms), because Whisper re-encodes its rolling window on every GPU step and 100 ms chunks yield only 2–3 frames per step. Even so, the GPU stays at 73% of the 40 ms budget.
2. **Streaming costs 4–7% LSE-C** vs offline, from truncated right-context in Whisper's bidirectional encoder. Offset is 0 everywhere.
3. **Lookahead hypothesis rejected.** More lookahead (120 → 320 ms) changes LSE-C by at most ±0.08, inside the window noise (±0.3–1.0), while adding 200 ms of latency. Lookahead is set to the 120 ms minimum, which MuseTalk's ±2-frame audio window requires anyway.
4. **TTFF is a misleading headline on its own:** with 500 ms chunks it looks best (104 ms), yet the viewer waits 525–725 ms, because TTFF starts counting only once half a second of speech has been buffered into the first chunk. Speech→frame latency is the honest metric and is reported alongside TTFF.

**Decision:** **chunk 100 ms, lookahead 120 ms.**
- Speech→frame **208 ms p50 / 279 ms p95**; TTFF 183 ms.
- 25.2 fps sustained; LSE-C 4.55 (offline 4.84, real video 5.02).
- This is now the default in `StreamConfig`, the benchmark, the server and the browser client.

**Latency budget at the selected config (p50 208 ms):**
- chunk buffering ~50 ms on average (half of 100 ms)
- lookahead 120 ms
- queueing + GPU (Whisper + UNet + TAESD for 2–3 frames) + compose ~40 ms

**Open artefact → E2e:** a texture switch between generated (softer) and real idle (sharper) mouth frames at speech onsets and offsets (`figures/idle_transition_smoke.jpg`).

**GPU incident 2 follow-up:**
- After the reboot, a 12-cycle subprocess stress test (H2D weight loads after idle gaps) **passed with no Xid**, so the fault was **not reproduced**.
- The runtime-D3 hypothesis is weakened, because incident 2 occurred with persistence mode on.
- `NVreg_DynamicPowerManagement=0x00` was applied as a harmless precaution (active from the next boot), but it is **not claimed as the fix**.
- Continuous GPU telemetry (temperature, power, clocks, throttle reasons, PCIe link; every 2 s) now runs during all jobs (`runs/gpu_telemetry.csv`) to capture state before any future fault.
- Driver change (565 NFB → 570 production) is held pending the 575/580 history.

## E3d — End-to-end WebSocket demo test (`scripts/ws_client_test.py`)

**Setup:** server = final model with the selected streaming config. The client streams test_a as 100 ms int16 chunks at real-time pace, like the browser does.

| Check | Result |
|---|---|
| Idle loop streamed on connect, before audio | 24 idle frames in 1.0 s (24 fps) |
| Chunk > 500 ms rejected | `{"type":"error","msg":"chunk > 500 ms"}` |
| Frames received | 750 / 750, contiguous, in order |
| Client-side TTFF (first chunk sent → first frame received) | **184 ms** (in-process benchmark: 183 ms) |
| Receive rate | 25.1 fps |
| Server stats | 606 generated + 144 idle (scripted pauses), frame latency p50 62 / p95 77 ms |
| Lip sync of frames received over the socket | **LSE-C 4.61, LSE-D 8.33, offset 0** (in-process streaming: 4.55 / 8.36) |

The transport (JPEG q85 over a localhost WebSocket) adds no measurable latency or sync loss. Microphone capture in the browser was tested manually (see README).

### E3d follow-up — bug found in the manual browser test, fixed and re-verified in a real browser

- **Reported by the manual test** (screen recording, 2026-11-26 22:05): the page showed **47–48 fps** and the speech dot never lit up.
- **Root cause (client JS):** the page opened a WebSocket on load for the idle loop, and *Start mic* / *Stream file* opened a **second** one. The first socket never received audio, so it kept streaming idle frames at 25 fps. Both streams drew to one canvas, interleaving idle and live frames (lips appeared not to follow the voice) and driving the dot with conflicting flags.
- **Why the scripted test missed it:** `ws_client_test.py` re-implemented the protocol correctly (one socket), instead of exercising the page's own JS.
- **Fix:**
  - `connect()` is idempotent; the stream reuses the idle socket.
  - Messages from stale sockets are ignored; out-of-order frames are dropped.
  - The page auto-reconnects to the idle loop after a stream ends and shows a status line.
  - The server logs session open/close, stream start/end with stats, and warns when more than one session is active.
- **New test `scripts/browser_e2e.py`:** headless Chrome running the real page, with a fake microphone playing the test_a audio, sampled over DevTools.

| | Before fix | After fix |
|---|---|---|
| WebSockets open while streaming | 2 | **1** |
| Drawn fps | 47–48 | **24.8** |
| Drawn frames that are live during streaming | interleaved | **100%** |
| Speech dot on (of live frames) | ~0 | **81%**; off exactly during the scripted pause |

## E2e — Idle state: how silence is rendered inside a streaming session

**Problem (seen in the E3c smoke test):** real idle frames are sharper than generated frames, so the mouth texture visibly "pops" whenever the VAD switches between them.

**Metric:**
- **texture_jump** = the max frame-to-frame change in mouth-crop sharpness (Laplacian variance) within ±4 frames of each switch, divided by the median change elsewhere. 1.0 means a switch looks like ordinary motion.
- Also reported: silence mouth openness (landmarks), LSE on the speech part, GPU duty, and speech→frame latency.

**Setup:** final model, chunk 100 / lookahead 120 ms, input [1.6 s silence | test_a | 1.6 s silence], real-time paced. The first run used 1.5 s padding, whose half-frame cut produced offset 1 in all variants; it was re-run with frame-aligned 1.6 s (offset 0).

| Variant | Switches | Jump mean / max | Silence openness median / p90 (real idle 0.015) | GPU frames | LSE-C | LSE-D | Speech→frame p50 |
|---|---|---|---|---|---|---|---|
| E2e.0 real idle, 3-frame fade (old default) | 20 | 5.74× / 10.69× | 0.015 / 0.022 | 74% | 4.64 | 8.28 | 206 ms |
| **E2e.1 generate through silence** | 20 VAD edges, no texture switch | **1.65× / 2.45×** | 0.022 / 0.040 | 100% | **4.68** | 8.21 | 240 ms |
| E2e.2 real idle, 8-frame fade | 20 | 2.99× / 6.88× | 0.015 / 0.022 | 76% | 4.54 | 8.33 | 205 ms |
| E2e.3 hybrid (bridge pauses < 1 s) + 8-frame fade | 6 | 5.23× / 7.62× | 0.017 / 0.022 | 83% | 4.57 | 8.33 | 234 ms |

![silence](figures/E2e_silence_compare.jpg)
*Tail silence, every 5th frame. Top: real idle (E2e.0). Bottom: generated silence (E2e.1): closed and stable, softer texture.*

**Findings:**
- The old switch was a **5.7× (up to 10.7×) texture discontinuity**: the artefact is real and large.
- Fades only spread it out (E2e.2: 3.0×).
- Bridging short pauses cuts the number of switches from 20 to 6, but each remaining switch is still sharp (E2e.3).
- Only removing the switch (E2e.1) makes boundaries look like normal motion. The generated silent mouth is closed (2.2% vs 1.5% of face height) with no visible jitter.

**Decision: `idle_mode="generate"` is the streaming default.**
- Final streaming numbers: speech→frame **240 ms p50 / 279 ms p95**, TTFF 182 ms, 25.1 fps, LSE-C 4.68.
- Before any audio arrives, the server still streams the real idle loop at zero GPU cost (one switch per session, at stream start).
- The remaining softness is a decoder-resolution property that E4d (identity-distilled TAESD) targets.

### E2e follow-up (2026-11-28): room-tone re-test and revised default

**Trigger:** in a manual live test the user preferred the previous behaviour (real footage in pauses). Hypothesis: a real mic never delivers digital silence, so room noise fed to the generator might make the silent mouth twitch, which the zero-silence E2e test could not show.

**Test:** the same streaming setup, with the silences filled with **real room tone** (identity take 2.0–7.0 s, mouth closed). New metric: **silence jitter** = mean frame-to-frame change in landmark mouth openness on consecutive silence frames.

| Mode | Silence audio | Texture jump | Silence openness med / p90 | Silence jitter | LSE-C | Speech→frame p50 |
|---|---|---|---|---|---|---|
| real footage | zeros | 5.74× | 0.015 / 0.022 | 0.0060 | 4.64 | 206 ms |
| generate | zeros | 1.65× | 0.022 / 0.040 | 0.0050 | 4.68 | 240 ms |
| real footage | room tone | 5.86× | 0.015 / 0.022 | 0.0059 | 4.68 | 205 ms |
| generate | room tone | 1.66× | 0.022 / 0.028 | **0.0036** | 4.72 | 241 ms |

**Result:** the hypothesis is **refuted**. Room noise does not make the generated mouth move; it is steadier than real footage, which carries natural micro-motion and landmark noise.

**What does differ, and is not captured by these metrics:**
- **Realism in pauses:** real mode shows the sharp real mouth in ~25% of frames, while generate mode is uniformly softer.
- **Latency:** generate mode adds 34 ms.

**Revised decision:** the user, watching the live result, preferred real footage in pauses. Both modes are valid, measured trade-offs (consistency versus realism and sharpness), and this is a perceptual call, so the default returns to `idle_mode="real"`. Final streaming numbers revert to E3c: **speech→frame 206–208 ms p50 / 278 ms p95**, LSE-C 4.55–4.68. `--idle-mode generate` (`make serve IDLE_MODE=generate`) stays available. A mouth texture closer to the real footage (E4d, sharper decoder) would remove the trade-off.

**Lesson recorded:** the texture-jump metric measured one perceptual property, not overall preference. A short live A/B with the end user overruled a metric-driven default; that is the correct outcome when the metric covers only part of what "natural" means.
