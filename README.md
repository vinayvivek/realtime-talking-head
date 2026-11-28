# Real-time talking head: one identity video + streaming speech → lip-synced video

J&W Nexus take-home, **Track B (Tavus)**.

**Walkthrough video:** [project walkthrough and live demo (Google Drive)](https://drive.google.com/file/d/1FYdejfMBqPIdB6PzE55zmICltCrCZckB/view?usp=sharing)

The pipeline turns one reference identity (a 2-minute phone video of me) plus streaming speech audio into a lip-synced talking-head video in real time, on a **6 GB laptop GPU** (RTX 4050 Laptop, 55 W).

- **Base model:** MuseTalk 1.5 (single-step latent inpainting).
- **Fine-tuning:** person-specific LoRA, trained on 80 s of my video in **0.61 GPU-hours**.
- **Decoder:** TAESD.
- **Streaming:** a streaming engine with an idle state, served over WebSocket to a browser.

**Headline:** fine-tuning raises lip-sync confidence (LSE-C) from 2.94 to **4.84** (real video: 5.02) and identity from 0.848 to **0.930**. Streaming runs at **25 fps** with **~100–180 ms** to first frame. [Full results](#results).

## Setup

Requirements:
- Linux, NVIDIA GPU with ≥ 6 GB VRAM
- CUDA 12 driver
- `ffmpeg`, [`uv`](https://github.com/astral-sh/uv), `git`
- optional: Google Chrome, for the browser test

```bash
git clone https://github.com/vinayvivek/realtime-talking-head.git && cd realtime-talking-head
make setup     # uv env (pinned) + isolated SyncNet eval env + third-party repos at pinned commits
make weights   # all model weights from official sources (Hugging Face, pytorch.org, Google Drive for face parsing)
```

**Data: use mine (to replicate) or record your own.**

*Option A: replicate my results with my recordings.* The three phone videos I recorded for this assignment are in the [`data-v1` release](https://github.com/vinayvivek/realtime-talking-head/releases/tag/data-v1) (too large for the repo itself). `configs/data.yaml` already holds their time ranges.

```bash
make sample-data        # 3 raw recordings -> data/raw/, checksums verified (then make data / cache / train below)
make sample-data-all    # + processed data, training cache and every experiment output -> skip straight to make run
```

*Option B: build your own avatar.* Put your recordings in `data/raw/`:
- `identity.mp4`: 1–2 min, talking, with silent idle segments
- `speech30.mp4`: a different take, used for the test clip
- `free_talk.mp4`: optional, unscripted

Then edit the time ranges in `configs/data.yaml` (idle / train / val / test splits).

Either way, run:

```bash
make data      # canonical 720x720 25 fps canvas, 16 kHz audio (with phone-latency correction), face tracks, manifest
make cache     # frozen-network features for training
make train RUN_ID=E4a     # person-specific LoRA (~37 min on an RTX 4050 Laptop)
```

**Environment variables** (no API keys or secrets are needed):

| Variable | Default | Purpose |
|---|---|---|
| `TH_LOG_LEVEL` | `INFO` | log level |
| `TH_JSON_LOGS` | unset | `1` = structured JSON logs |
| `PYTORCH_CUDA_ALLOC_CONF` | set by the Makefile to `expandable_segments:True` | reduces fragmentation on 6 GB |
| `LORA`, `DECODER`, `IDLE_MODE` | `ckpt/E4a/lora_best.pt`, `taesd`, `real` | Makefile overrides |

## Commands

**Single run command:**

```bash
make run
```

It renders the **30 s lip-synced clip** (720×720, fine-tuned model, curated idle loop) to `outputs/final/test_a_30s.mp4`, then runs the **streaming benchmark** (100 ms chunks, real-time paced, 5 repeats), reporting TTFF, sustained FPS and speech→frame latency.

**Live demo:** `make serve`, then open http://127.0.0.1:8000. You can use the microphone or stream a WAV/MP3 file. The idle loop plays until audio arrives.

**Other targets:**
- `make eval EXP=<id>`: re-run any experiment from `experiments/registry.yaml`
- `make stream`: streaming benchmark only
- `make test`: unit tests

GPU targets check free GPU memory first and refuse to start if the job would not fit (e.g. `make run` while `make serve` is running on a 6 GB GPU). Sharing the GPU with a screen recorder or browser is fine, though it can lower measured speed.

## Repository map

| Path | Contents |
|---|---|
| `src/talkinghead/` | `data/` ingest + faces · `models/` MuseTalk wrapper · `infer/` avatar + offline · `train/` cache + LoRA · `stream/` engine, bench, server, browser client · `eval/` metrics |
| `samples/` | output videos: final 30 s clip, before/after, streamed (see [`samples/README.md`](samples/README.md)) |
| `ckpt/E4a/` | fine-tuned LoRA: `lora_best.pt` (used by `make run`) plus the step 250–1500 checkpoints, training config and validation history |
| `runs/` | raw console logs of the experiment chains, streaming sweep and demo server, plus GPU telemetry (from the driver-fault investigation) |
| `data/` | `manifest.json` (hashes of every input), `raw/SHA256SUMS`, `inspect/` (E0 contact sheets); the recordings themselves are in the `data-v1` release |
| `configs/` | data protocol and splits, training config |
| `experiments/` | `registry.yaml` (every experiment: hypothesis, args, decision), `log.csv` + `runs/*.json` (metrics) |
| `docs/` | requirements, research, architecture, plan, data inspection, **experiment report**, auto-generated **results summary**, [artefact notes](docs/artefacts.md), [third-party list](docs/third_party.md), [write-up](docs/writeup.md) |
| `scripts/` | experiment runner, streaming sweep, plots, SyncNet scorer, WebSocket / browser end-to-end tests, GPU preflight |
| `tests/` | invariant unit tests (crop rule, ping-pong loop, streaming ≡ offline features, loss rewrite) |

## How it works

```
offline (once per identity)                      runtime (streaming)
identity.mp4 ─► 25 fps 720² canvas, audio −120 ms   audio chunks ≤500 ms ─► rolling Whisper-tiny window (lookahead 120 ms)
            ─► FAN-68 landmarks, MuseTalk crop        ─► VAD per 40 ms frame ─► speech: UNet(+LoRA) 1 step ─► TAESD
            ─► curated idle loop (ping-pong)          ─► silence: real idle frame (no inference)
            ─► latents, face-parsing blend masks      ─► paste 256² face into 720² frame ─► JPEG over WebSocket
            ─► LoRA fine-tune (L1+VGG+SyncNet)
```

Key decisions, each backed by an experiment in [`docs/06_experiments.md`](docs/06_experiments.md):
- **Fixed the phone's 120 ms audio lag first.** SyncNet found offset −3 frames in 12 of 12 windows; uncorrected, the model would learn the lag.
- **TAESD instead of the SD-VAE decoder:** 2.5× faster with no measurable task-metric cost.
- **LoRA trained through TAESD:** 9× the throughput of SD-VAE on 6 GB.
- **References from the idle bank:** the same reference distribution as at inference.
- **Lowest lookahead:** more audio context gave no measurable sync gain and added 200 ms.
- **Real footage in pauses:** chosen in a live A/B over a metric-optimal alternative.

## Results

**Sample videos:** [`samples/`](samples/): the final 30 s clip, before/after comparisons on both test clips, and streamed output (in-process and over WebSocket). The fine-tuned LoRA is in `ckpt/E4a/`.

All measured; details in [`docs/07_results_summary.md`](docs/07_results_summary.md), every number traces to a run in `experiments/`.

**How to read the metrics:**

| Metric | Better | What it measures | Real video |
|---|---|---|---|
| LSE-C | higher ↑ | SyncNet confidence that mouth and audio match (mismatched audio: 0.36) | 5.02 |
| LSE-D | lower ↓ | SyncNet distance between mouth and audio embeddings | 7.91 |
| ArcFace identity | higher ↑ | cosine similarity to my real face (0–1) | 0.954 |
| Mouth LPIPS | lower ↓ | perceptual difference from the real frame, mouth region (reconstruction mode) | 0 (identical) |
| PSNR | higher ↑ | pixel fidelity vs the real frame (dB) | — |
| Time-to-first-frame (TTFF) | lower ↓ | first audio chunk sent → first generated frame | — |
| Sustained FPS | 25 = real time | output frame rate while streaming | 25 |
| Speech→frame latency | lower ↓ | audio arrives → the frame for that audio is ready | — |


**Fine-tuning before/after** (30 s test clip, never used in training; same pipeline, only the weights differ):

| | Pretrained | **Fine-tuned (LoRA)** | Real video |
|---|---|---|---|
| LSE-C ↑ (30 s clip / 71 s unscripted clip) | 2.94 / 3.68 | **4.84 / 5.93** | 5.02 / 6.01 |
| LSE-D ↓ (30 s / 71 s) | 9.93 / 10.11 | **8.44 / 8.37** | 7.91 / 8.15 |
| Identity, ArcFace cosine ↑ | 0.848 | **0.930** | 0.954 |
| Mouth LPIPS ↓ (reconstruction) | 0.369 | **0.294** | — |
| Offline FPS | 34.2 | 34.0 | — |

- All 10 independent 10 s test windows improved on both sync metrics.
- Training: 1,990 frames (79.6 s), 2.99 M trainable parameters, 0.61 GPU-h, peak 3.6 GB.

**Streaming** (chunks ≤ 500 ms; selected: 100 ms chunks, 120 ms lookahead; real-time paced, median of 3 runs):

| Time-to-first-frame | Sustained FPS | Speech→frame latency p50 / p95 | Streamed LSE-C | Peak VRAM |
|---|---|---|---|---|
| **183 ms** | **25.2** (real time) | **208 / 279 ms** | 4.55 | 1.9 GB |

Over the WebSocket to a browser: 184 ms TTFF, 25.1 fps, LSE-C 4.61, verified by a headless-Chrome test with a fake microphone.

| | |
|---|---|
| ![results](docs/figures/results.png) | ![training](docs/figures/E4a_training.png) |
| ![streaming](docs/figures/E3c_streaming.png) | ![before/after](docs/figures/before_after_test_a_grid.jpg) |

## Limitations

- **Person-specific:** one speaker, one session and lighting. Cross-identity generalisation is not measured.
- **The mouth is softer than real footage** (256 px generation + TAESD); see [artefacts](docs/artefacts.md).
- **No speech-driven head motion:** head motion and blinks come from the idle loop.
- Evaluation uses ArcFace weights that are licensed for non-commercial research only.
