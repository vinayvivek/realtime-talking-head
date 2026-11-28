"""E2e: idle-state variants through the real streaming engine (final model, selected stream config).

Stage `render` (GPU, one process): for each variant stream [1.5 s silence | test_a speech | 1.5 s silence] at
real-time pace; write video + per-frame info (VAD speech flag, mix, generated).
Stage `measure` (CPU + SyncNet subprocess as the only GPU user):
  texture_jump   at each VAD speech<->silence boundary: max |Δ sharpness| within ±4 frames, divided by the median
                 |Δ sharpness| of frames > 8 frames from any boundary (1.0 = boundary looks like normal motion)
                 sharpness = variance of the Laplacian of the grey mouth crop (fixed crop from idle-bank landmarks)
  silence_open   mouth openness (landmarks, CPU) on silence frames > 6 frames from a boundary, vs the real idle bank
  lse_c / lse_d  on the speech part (1.5-31.5 s)
  gen_frac       fraction of frames that ran the GPU generator

Usage: python scripts/run_idle_eval.py render && python scripts/run_idle_eval.py measure
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

VARIANTS = {"E2e.0": {"idle_mode": "real", "ramp_frames": 3},
            "E2e.1": {"idle_mode": "generate", "ramp_frames": 3},
            "E2e.2": {"idle_mode": "real", "ramp_frames": 8},
            "E2e.3": {"idle_mode": "real", "ramp_frames": 8, "vad_hangover": 25},  # hybrid: bridge pauses < 1 s
            "E2e.0r": {"idle_mode": "real", "ramp_frames": 3},       # "r" = silences contain real room tone
            "E2e.1r": {"idle_mode": "generate", "ramp_frames": 3}}
ROOMTONE = {"E2e.0r", "E2e.1r"}
OUT = ROOT / "outputs" / "stream"
LEAD = TAIL = 1.6  # whole frames (40 x 40 ms) so the speech cut is frame-aligned


def render() -> None:
    from talkinghead.infer.offline import load_audio_segment
    from talkinghead.stream.bench import build, run_stream, warmup
    from talkinghead.stream.engine import SR, StreamConfig
    from talkinghead.utils.common import load_yaml

    speech = load_audio_segment(load_yaml(ROOT / "configs" / "data.yaml")["splits"]["test_a"][0])
    z = lambda s: np.zeros(int(s * SR), np.float32)  # noqa: E731
    wav = np.concatenate([z(LEAD), speech, z(TAIL)])
    # room tone: the identity take's silent segment (2.0-7.0 s, mouth closed) = what a real mic hears in silence
    from talkinghead.utils.common import DATA as _D
    from talkinghead.utils.media import load_wav as _lw
    room = _lw(_D / "processed" / "identity" / "audio16k.wav")[int(2.0 * SR): int(7.0 * SR)]
    rt = lambda s: np.resize(room, int(s * SR)).astype(np.float32)  # noqa: E731
    gaps = np.abs(speech) < 1e-3                              # digital-silence samples inside test_a (none expected)
    wav_room = np.concatenate([rt(LEAD), speech, rt(TAIL)])
    model, av = build("taesd", str(ROOT / "ckpt/E4a/lora_best.pt"), "idle_curated")
    warmup(model, av, 8)
    only = sys.argv[2:] or list(VARIANTS)
    for vid, kw in VARIANTS.items():
        if vid not in only:
            continue
        scfg = StreamConfig(lookahead_ms=120, max_batch=8, **kw)
        r = run_stream(model, av, wav_room if vid in ROOMTONE else wav, scfg, 100, unthrottled=False,
                       out=OUT / f"{vid}.mp4")
        (OUT / f"{vid}.timing.json").write_text(json.dumps(r))
        print(vid, {k: round(v, 1) for k, v in r.items() if isinstance(v, float)}, flush=True)


def measure() -> None:
    import cv2

    from talkinghead.data.faces import LandmarkDetector, mouth_openness
    from talkinghead.eval.metrics import lse
    from talkinghead.utils.common import DATA, run
    from talkinghead.utils.exp_log import log_run
    from talkinghead.utils.media import iter_frames

    lm = np.load(DATA / "processed" / "identity" / "faces.npz")["landmarks"][int(7.3 * 25): int(17.0 * 25)]
    m = lm[:, 48:68]
    x0, y0 = np.median(m.min(1), 0)
    x1, y1 = np.median(m.max(1), 0)
    pad = 0.35 * (x1 - x0)
    crop = (int(y0 - pad), int(y1 + pad), int(x0 - pad), int(x1 + pad))
    idle_open = float(np.median(mouth_openness(lm)))
    det = LandmarkDetector(device="cpu")

    results = {}
    clips = []
    only = sys.argv[2:] or list(VARIANTS)
    for vid in [v for v in VARIANTS if v in only]:
        info = json.loads((OUT / f"{vid}.frames.json").read_text())
        speech = np.array([i["speech"] for i in info])
        gen = np.array([i["generated"] for i in info])
        frames = list(iter_frames(OUT / f"{vid}.mp4"))
        sharp = np.array([cv2.Laplacian(cv2.cvtColor(f[crop[0]:crop[1], crop[2]:crop[3]], cv2.COLOR_BGR2GRAY),
                                        cv2.CV_64F).var() for f in frames])
        d = np.abs(np.diff(sharp))
        bounds = np.where(np.diff(speech.astype(int)) != 0)[0]
        near = np.zeros(len(d), bool)
        for b in bounds:
            near[max(0, b - 8): b + 9] = True
        base = np.median(d[~near])
        jumps = [d[max(0, b - 4): b + 5].max() / base for b in bounds]
        far_sil = [i for i in range(len(frames)) if not speech[i] and not near[min(i, len(near) - 1)]]
        opens = []
        for i in far_sil:
            p = det(frames[i])
            opens.append(float(mouth_openness(p)) if p is not None else np.nan)
        o = np.array(opens)
        cons = [abs(o[k + 1] - o[k]) for k in range(len(o) - 1) if far_sil[k + 1] == far_sil[k] + 1]
        jitter = float(np.nanmean(cons)) if cons else float("nan")
        opens = [v for v in opens if not np.isnan(v)]
        clip = OUT / f"{vid}_speech.mp4"
        run(["ffmpeg", "-y", "-v", "error", "-ss", str(LEAD), "-t", "30", "-i", str(OUT / f"{vid}.mp4"),
             "-c:v", "libx264", "-crf", "14", "-c:a", "aac", str(clip)])
        clips.append(clip)
        timing = json.loads((OUT / f"{vid}.timing.json").read_text())
        results[vid] = {"boundaries": int(len(bounds)), "texture_jump_mean": float(np.mean(jumps)),
                        "texture_jump_max": float(np.max(jumps)), "silence_open_median": float(np.median(opens)),
                        "silence_open_p90": float(np.percentile(opens, 90)), "idle_bank_open_median": idle_open,
                        "silence_mouth_jitter": jitter,
                        "gen_frac": float(gen.mean()), "silence_frames_measured": len(opens),
                        "gpu_ms_per_generated_frame": timing["gpu_ms_per_generated_frame_p50"],
                        "speech_to_frame_ms_p50": timing["speech_to_frame_ms_p50"],
                        "sustained_fps": timing["sustained_fps"]}
    for vid, s in zip([v for v in VARIANTS if v in only], lse(clips)):
        results[vid].update({"lse_c": s.get("lse_c"), "lse_d": s.get("lse_d"), "offset": s.get("offset")})
        log_run(vid, "E2e", json.dumps(VARIANTS[vid]), "test_a(stream)+silence", VARIANTS[vid],
                {**results[vid], "fps": results[vid]["sustained_fps"]})
        print(vid, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in results[vid].items()}))
    path = ROOT / "experiments" / "runs" / "E2e.json"
    prev = json.loads(path.read_text())["results"] if path.exists() else {}
    path.write_text(json.dumps({"variants": VARIANTS, "crop": crop, "results": {**prev, **results}}, indent=2))


if __name__ == "__main__":
    {"render": render, "measure": measure}[sys.argv[1]]()
