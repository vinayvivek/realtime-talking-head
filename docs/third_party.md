# Third-party code, models, data and AI assistants

Licences for Hugging Face models were read from each model card's metadata on 2026-11-28.

## Models (weights)

| Model | Used for | Source | Licence |
|---|---|---|---|
| MuseTalk 1.5 UNet | base generator, fine-tuned with LoRA | [TMElyralab/MuseTalk](https://huggingface.co/TMElyralab/MuseTalk) | MIT |
| sd-vae-ft-mse | latent encoder (always), decoder in E1 | [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) | MIT |
| TAESD | fast latent decoder (final pipeline, training loss decoder) | [madebyollin/taesd](https://huggingface.co/madebyollin/taesd) | MIT |
| Whisper-tiny (encoder) | audio features | [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) | Apache-2.0 |
| LatentSync SyncNet (`latentsync_syncnet.pt`) | training sync loss only (not used for evaluation) | [ByteDance/LatentSync](https://huggingface.co/ByteDance/LatentSync) | OpenRAIL++ |
| BiSeNet face parsing (`79999_iter.pth`) + ResNet-18 | blend masks (via MuseTalk utilities) | [zllrunning/face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch), pytorch.org | MIT / BSD |
| face_alignment S3FD + 2DFAN4 | face detection, 68-point landmarks | [1adrianb/face-alignment](https://github.com/1adrianb/face-alignment) | BSD-3-Clause |
| VGG19 (ImageNet) | perceptual training loss | torchvision | BSD-3-Clause |
| SyncNet v2 + S3FD | **evaluation** (LSE-D / LSE-C) | [joonson/syncnet_python](https://github.com/joonson/syncnet_python), VGG Oxford | MIT (code); weights from the authors' site |
| InsightFace `buffalo_l` (ArcFace R50) | **evaluation** (identity similarity) | [deepinsight/insightface](https://github.com/deepinsight/insightface) | code MIT; **weights non-commercial research only** (evaluation use only) |
| LPIPS (AlexNet) | **evaluation** (reconstruction perceptual distance) | [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) | BSD-2-Clause |

## Third-party code

| Code | How it is used |
|---|---|
| [MuseTalk](https://github.com/TMElyralab/MuseTalk) @ `2536eaf` | Cloned by `scripts/setup_third_party.sh`, not vendored. Imported: face-parsing module, VGG/pyramid loss, SyncNet model definition, Wav2Lip-style mel. Re-implemented in `src/` (no upstream import-time side effects): inference wrapper, crop rule, audio-window slicing, blending. |
| [syncnet_python](https://github.com/joonson/syncnet_python) @ `907c0b5` | Cloned; run unmodified in an isolated env by `scripts/syncnet_score.py`. |
| [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) `evaluation/scores_LSE` | **Protocol reference only** (LSE-D = min mean distance over ±15 shifts, LSE-C = median − min). Re-computed from syncnet_python outputs; no Wav2Lip weights used. |
| [LiveTalking](https://github.com/lipku/LiveTalking) | **Design reference only** (silence-skip idle loop, 20 ms audio sub-frames). No code copied. |
| Python libraries | PyTorch, diffusers, transformers, peft, bitsandbytes, accelerate, OpenCV, librosa, soundfile, scikit-image, lpips, insightface, onnxruntime-gpu, face-alignment, FastAPI, uvicorn, websockets, webrtcvad, scenedetect, matplotlib (versions pinned in `pyproject.toml` / `uv.lock`) |
| Tools | ffmpeg (I/O, encoding), uv (environments), Google Chrome headless (browser end-to-end test) |

## Data

The only data is the candidate's own recordings: an identity video, a speech clip and an unscripted clip, all of the candidate. No public datasets and no other person's likeness or voice were used. Raw media is never committed (`.gitignore`).

## AI assistants

| Assistant | Use |
|---|---|
| Claude Code (Anthropic) | Pair-programming and research assistant throughout: literature and model research, code implementation, experiment execution and analysis, debugging, documentation drafting. All decisions, results and code were reviewed and directed by the author. All metrics come from executed runs recorded in `experiments/`. |
