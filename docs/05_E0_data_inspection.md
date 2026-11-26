# E0 — Data inspection (2026-11-26)

Raw files are in `data/raw/`. They are read-only, with checksums in `SHA256SUMS`. Contact sheets are in `data/inspect/`.

| File | Duration | Video | Audio | Speech / silence (−40 dB, ≥0.5 s) |
|---|---|---|---|---|
| identity.mp4 | 117.1 s | HEVC 1080×1920 (portrait via rotation flag), nominal 30 fps, avg 30.12 → **VFR-ish** | AAC 48 kHz stereo, mean −26.8 dB, peak −3.4 dB | idle 0–17.4 s · speech 17.4–109.3 s (~92 s) · idle 109.3–117.1 s |
| speech30.mp4 | 44.3 s | same | mean −25.1 dB, peak −3.1 dB | speech 2.0–43.0 s; scripted pauses 23.0–25.6 s and 31.0–34.5 s |
| free_talk.mp4 | 71.3 s | same | mean −25.0 dB, peak −3.4 dB | speech 1.6–70.5 s, one short pause at 24.3 s |

## Visual check

**Good:**
- Frontal face, plain light background, even lighting.
- Face is ~500 px wide in the source, so it is well above the model's 256² crop: no upscaling needed.
- Same clothes and session in all three takes.
- No clipping in the audio.

**Things to watch:**
- **Glasses** (frame edges cross the upper face): the model only repaints the lower face, so the impact should be low. Check for frame-edge artefacts at the crop boundary.
- **Beard and moustache:** this is MuseTalk's documented weakness (loses lip colour and moustache). It's the main thing fine-tuning should fix, and it's a good before/after test.
- **Gaze:** occasional upward glances while reading or recalling. Harmless for lip-sync.
- **Framing:** slight shifts between takes. Per-frame face tracking handles this.

## Preprocessing required

1. Apply the rotation, then resample to **constant 25 fps** (the source is variable rate, and the models expect 25 fps).
2. Downmix audio to mono and resample to 16 kHz.
3. Detect the face and track landmarks per frame, interpolating any missed frames.

## Revised data protocol

This replaces §1 of `04_plan.md`. Because `speech30` and `free_talk` were recorded **as video**, both have real ground truth. So the whole identity speech segment can be used for training and validation, and testing happens on takes that were never trained on.

| Set | Source | Size | Use |
|---|---|---|---|
| idle bank | identity 2.0–17.0 s and 109.5–116.5 s | ~22 s | base frames and idle loop; never a training target |
| train | identity 17.4–97.0 s | ~80 s ≈ 2,000 frames @25 fps | LoRA fine-tuning |
| val | identity 97.0–109.3 s | ~12 s | checkpoint selection |
| **test-A (deliverable)** | speech30 **13.0–43.0 s** (exactly 30.0 s, starts at a sentence boundary, contains both scripted pauses) | 30 s | headline LSE-C/D + identity; the required 30 s clip |
| test-A-recon | the same window using speech30's own frames as base | 30 s | PSNR/SSIM/LPIPS vs real video |
| test-B | free_talk (full) | 71 s | generalisation to unscripted speech |

The full 44 s `speech30` will also be rendered as an extra output. The **30.0 s window is the official deliverable**, because the assignment asks for a 30-second clip.
