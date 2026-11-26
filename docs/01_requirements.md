# Track B (Tavus) — Requirement Analysis

Source: `Take-Home_Assignment_Vinay_Kumar.docx` (J&W Nexus, 24 Nov 2026). Only Track B is implemented.
Every requirement below is quoted or paraphrased from the document; nothing is added.

## 1. Problem statement

> "Build a pipeline that turns one reference identity plus streaming speech audio into a lip-synced
> talking-head video, as close to real time as possible. You may fine-tune an existing model or build your own."

Note: the track is *named* after Tavus, but the document does **not** require the Tavus API. Using Tavus is
optional context only (see `02_research.md`).

## 2. Inputs / outputs

| | Specification (document) |
|---|---|
| Identity input | "a 1–2 minute phone video or a photo of yourself. Do not use any other real person's likeness." |
| Audio input | "a 30-second clip of your own speech … no clip will be provided." |
| Offline output | "A 30-second lip-synced clip at 512×512 or higher for the audio file." |
| Streaming output | audio "in chunks of 500 ms or less", "video frames are output progressively" |

Decision: use the **1–2 min video** (not the photo). It provides (a) person-specific fine-tuning data, (b) a
held-out segment with real ground truth for reference metrics, (c) natural idle motion (blinks, head sway).

## 3. Explicit requirements → implementation → validation

| ID | Requirement (doc) | Implementation component | Validation test |
|---|---|---|---|
| R1 | 30 s lip-synced clip ≥512×512 for the audio file | `infer_offline` → `outputs/final_30s.mp4` | `ffprobe` asserts W,H ≥ 512, duration ≈ audio duration ±1 frame, A/V muxed |
| R2 | Evidence fine-tuning/training improved results: before/after comparison | E1 (pretrained) vs E4 (fine-tuned), same inputs, same metric code | side-by-side video + metrics table from `experiments/log.csv` |
| R3 | … training configuration | `configs/*.yaml` frozen copy saved with each checkpoint | config hash stored in log |
| R4 | … data size | dataset manifest (frames, seconds, split) | `data/manifest.json` |
| R5 | … GPU hours | training loop wall-clock × GPUs logged | logged in `experiments/log.csv` |
| R6 | Streaming mode: audio chunks ≤500 ms, progressive frame output | `stream` module: chunked audio feeder → frame generator | unit test asserts chunk ≤500 ms; frames emitted before audio ends |
| R7 | Report time-to-first-frame | timestamp first chunk in → first frame out | `bench_stream.py`, reported p50/p95 over N runs |
| R8 | Report sustained FPS | frames out / wall time after warm-up | `bench_stream.py`; real-time ⇔ FPS ≥ 25 |
| R9 | Measured LSE-C and LSE-D | SyncNet (syncnet_python protocol) | `eval_sync.py`, sanity check on GT video |
| R10 | Identity similarity | face embedding cosine vs reference frames | `eval_identity.py`, sanity check GT-vs-GT |
| R11 | Notes on visible artefacts | qualitative review checklist | `docs/artefacts.md` with frame grabs |
| R12 | Idle state: natural face with no speech | VAD/silence → idle frame bank (closed-mouth, blinks), crossfade | test clip with silence gaps; visual check + mouth-openness metric during silence |
| R13 | Written answer: 3 months + 8 GPUs → production quality < 600 ms E2E | write-up section | — |

## 4. Submission requirements

| ID | Deliverable | Component |
|---|---|---|
| S1 | GitHub repo; README with setup, env vars, **single run command** | `README.md`, `make run` / `python -m talkinghead.run` |
| S2 | 3–5 min demo video, end to end | screen recording of streaming demo + offline result |
| S3 | Write-up ≤ 2 pages: architecture, key decisions, what didn't work, measured cost & latency | `docs/writeup.md` → PDF |
| S4 | Outputs: generated clips + metrics | `outputs/`, `experiments/log.csv` |
| S5 | List of third-party code, models and AI assistants used | `docs/third_party.md` |

## 5. Constraints

- Own likeness only; own voice only. No synthetic personal audio.
- Personal media is not uploaded to external services without explicit approval.
- Compute: 1× RTX 4050 Laptop, 6 GB VRAM (≈5.3 GB free with desktop running), 55 W cap; 31 GB RAM.
- Timeline: one-week window; core in 3 days, 2 days buffer.

## 6. What the document does *not* require (avoid scope creep)

- No Tavus API usage, no LLM / conversational loop, no TTS, no head-pose generation from audio,
  no specific model, no FID/FVD. Reference metrics (PSNR/SSIM/LPIPS) are optional extras, valid only on the
  held-out segment of the identity video where ground truth exists.

## 7. Success criteria (derived strictly from the requirements)

1. R1 clip exists, ≥512², in sync, recognisably the candidate.
2. Fine-tuned model beats pretrained baseline on LSE-C↑/LSE-D↓ and/or identity similarity, measured on the
   **30 s clip not used for training**, with config, data size and GPU hours reported.
3. Streaming mode works with ≤500 ms chunks; TTFF and sustained FPS measured honestly on this hardware.
4. Idle state looks natural.
5. Repo runs with one command; write-up ≤ 2 pages.
