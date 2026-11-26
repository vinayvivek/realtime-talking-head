# Research & Model Selection

Checked 2026-11-24. Every number is from the cited primary source. "n/d" means the source doesn't document it.
**No source reports measurements on a 6 GB / RTX 4050-class GPU, so every speed number below is an upper bound for our hardware.**

## 1. Tavus (context, not a dependency)

| Model | Role | Facts |
|---|---|---|
| Phoenix-4.5 (default since Sep 2026) | face rendering | zero-shot preview in ~1 min, background per-face tuning "a few hours" ([docs](https://docs.tavus.io/sections/faces/which-training-path)); marketing says "134 ms latency" with no definition ([cvi](https://www.tavus.io/cvi)) |
| Phoenix-4 | face rendering | 3D Gaussian splatting with implicit control; streaming audio encoder → long-term memory → distilled diffusion head that predicts **motion coefficients** → image decoder; causal and chunked; 1080p at 40 fps ([blog](https://www.tavus.io/blog/phoenix-4-real-time-human-rendering-with-emotional-intelligence)) |
| Hummingbird-0 | zero-shot lip-sync | 3D face reconstruction → audio animator → renderer; real-time capability not stated ([blog](https://www.tavus.io/blog/hummingbird-0-advancing-zero-shot-lip-synchronization-in-ai-generated-video)) |
| Raven-1/2 | perception | not relevant to Track B |
| Sparrow-2 | turn-taking, 55 ms median | not relevant to Track B; useful for the <600 ms answer ([blog](https://www.tavus.io/blog/latency-of-response-in-conversational-ai)) |

- **No Tavus weights are public.** The GitHub org holds only demos and forks, and Hugging Face has no `tavus` author.
- The only "fine-tuning" Tavus offers is hosted per-face training (`finetune_status`). It's a black box: no access to the base model or the tuned weights.
- Audio can drive a Tavus face: offline through the Async Video API (`audio_url`), and in real time through CVI Echo mode (base64 16 kHz audio chunks).
- **Custom faces need a paid plan** (~$22–59/mo), plus an upload of a ≥1080p, ~60 s face video, which Tavus also uses for **voice cloning**.
- ⇒ A Tavus reference is optional, and only with the candidate's explicit consent to upload. It isn't needed for any requirement.

Architecture lessons for the "3 months / 8 GPUs" answer:
- Predict motion rather than pixels with a distilled, causal, chunked head.
- Use a fast per-identity renderer.
- Stream continuous audio, including silence.
- Keep A/V sync within +45/−125 ms.

## 2. Open-source candidates

| Model | Face res | Reported speed | Infer VRAM | Train VRAM | Train code | License | Fit for us |
|---|---|---|---|---|---|---|---|
| **MuseTalk 1.5** | 256 face crop pasted back into the full frame | 30 fps+ V100 (README); LiveTalking: 42 fps 3080Ti, 72 fps 4090 | n/d | Stage 1 ~32 GB at bs8, Stage 2 ~54 GB at bs1 | ✅ (Apr 2025) | MIT code; weights usable commercially | **Primary** — single-step inference, cached avatar latents, streaming wrapper exists |
| Wav2Lip | 96×96 | LiveTalking wav2lip256: 60 fps 3060 | small | small | ✅ | **non-commercial** (LRS2) | Baseline only: 96 px mouth is blurry at 512 |
| LatentSync 1.5/1.6 | 256/512 | n/d (20–50-step diffusion) | ≥8 / ≥18 GB | 20–55 GB | ✅ | Apache-2.0 | ✗ won't fit in 6 GB and isn't real-time. Its stable SyncNet is reusable as a loss |
| SadTalker | 256/512 | n/d | n/d | — | ✗ | Apache-2.0 | ✗ offline single-image 3DMM, no training code |
| Ditto | 512 head | RTF 0.895, FFD 385 ms (A100) | n/d | A100 | ✅ (MotionDiT only) | Apache-2.0 | ✗ identity comes from one reference image; renderer can't be fine-tuned; TRT engines need conversion |
| Ultralight-DH | n/d | <10 ms/frame (2080, ONNX) | n/d | n/d | ✅ | Apache-2.0 | Stretch: wants 3–5 min of video; we have 1–2 |
| ER-NeRF / TalkingGaussian / SyncTalk / GeneFace++ | ~512 | n/d | n/d | n/d | ✅ | MIT / research-only / CC BY-NC / MIT | ✗ need 3–5 min of video, hours of preprocessing, CUDA 11.3 / PyTorch 1.12 extensions |
| SoulX-FlashHead (2026) | 512 | Lite 96 fps (4090/H20) | n/d | 32×H20 | ✗ | Apache-2.0 code, weights n/d | Related work only (1.3B DiT, no training code) |
| LiveTalking | (framework) | — | — | — | — | Apache-2.0 | **Reference design** for streaming and idle |

Sources: [MuseTalk](https://github.com/TMElyralab/MuseTalk), [paper](https://arxiv.org/html/2410.10122v3),
issues [#252](https://github.com/TMElyralab/MuseTalk/issues/252) (sync drift after fine-tune),
[#396](https://github.com/TMElyralab/MuseTalk/issues/396) (~15 fps on a 4090 with stock code),
[#409](https://github.com/TMElyralab/MuseTalk/issues/409) (mmcv breakage);
[Wav2Lip](https://github.com/Rudrabha/Wav2Lip); [LatentSync](https://github.com/bytedance/LatentSync);
[SadTalker](https://github.com/OpenTalker/SadTalker); [Ditto](https://github.com/antgroup/ditto-talkinghead);
[Ultralight](https://github.com/anliyuan/Ultralight-Digital-Human); [ER-NeRF](https://github.com/Fictionarry/ER-NeRF);
[TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian); [SyncTalk](https://github.com/ZiqiaoPeng/SyncTalk);
[SoulX-FlashHead](https://github.com/Soul-AILab/SoulX-FlashHead); [LiveTalking](https://github.com/lipku/LiveTalking).

## 3. MuseTalk 1.5 details that matter

- **Architecture:** SD-1.4-shaped UNet (≈850M params; `unet.pth` is 3.40 GB fp32). It does **single-step** inpainting of the lower half of the face in the `sd-vae-ft-mse` latent space. Whisper-tiny audio features enter through cross-attention.
- **Official losses:** Stage 1 is L1 + VGG perceptual (0.01). Stage 2 adds face and mouth GANs (0.01), feature matching, and a SyncNet loss (0.05, LatentSync's SyncNet, 16 frames).
- **Documented limitations:**
  - The 256 face looks soft at higher resolution.
  - Lip colour and moustache are sometimes lost.
  - Per-frame jitter, because there's no temporal module.
- **Likely bottleneck on our GPU (to be verified in E3):** the full SD-VAE decoder at 256². A drop-in candidate is **TAESD** ([madebyollin/taesd](https://github.com/madebyollin/taesd), MIT), a tiny decoder for the same latent space.

## 4. Selection

| Role | Choice | Why for *this* assignment |
|---|---|---|
| Primary model (fine-tuned) | MuseTalk 1.5 + LoRA | Only candidate meeting all four: fits 6 GB for inference, has training code, real-time-capable single step, licence clean. Person-specific LoRA targets the identity texture (teeth, lips, skin) MuseTalk is known to lose |
| "Before" point | MuseTalk 1.5 pretrained, same pipeline | Before/after differs only in weights |
| Cheap external baseline | Wav2Lip (eval only) | Brackets the sync-vs-resolution trade-off; non-commercial licence is fine for a benchmark |
| Streaming/idle design | Re-implemented after LiveTalking's pattern | 20 ms audio sub-frames, silence-skip, idle frame loop; we write a smaller version instead of vendoring its WebRTC stack |
| Decoder speed option | TAESD (optionally distilled on the identity) | Targets the measured bottleneck rather than a guessed one |

Rejected with reasons: LatentSync (VRAM), Ditto (no identity fine-tuning), the NeRF/3DGS family (data length, legacy CUDA, licences), SadTalker (offline, no training code), SoulX (no training code, size).

## 5. Metric tooling

- **LSE-C / LSE-D:** [joonson/syncnet_python](https://github.com/joonson/syncnet_python) (MIT) with Wav2Lip's [`evaluation/scores_LSE`](https://github.com/Rudrabha/Wav2Lip/tree/master/evaluation) protocol, run in an isolated environment. No ground truth is needed.
- **Identity:** InsightFace ArcFace `buffalo_l` cosine similarity (code MIT; **weights non-commercial research only**, disclosed). facenet-pytorch (VGGFace2) is a cross-check.
