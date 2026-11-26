"""E0 ingestion: phone recordings -> canonical 25 fps square canvas video + 16 kHz mono audio.

Per take:
  1. Detect the face on ~24 evenly spaced frames of the (auto-rotated) source.
  2. Choose ONE fixed square crop for the whole take (full source width, face centred at
     `face_center_frac` of the height). A fixed crop never adds motion; per-frame crops would.
  3. ffmpeg: crop -> lanczos resize to `canvas` -> fps=25 (timestamp-based resampling keeps A/V sync).
  4. Audio: 16 kHz mono PCM for the models, 48 kHz copy for final muxing.

Usage:  python -m talkinghead.data.ingest [--config configs/data.yaml]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ..utils.common import DATA, ROOT, get_logger, load_yaml, run, sha256_file
from ..utils.media import iter_frames, probe, video_size

log = get_logger("ingest")


def _face_boxes(src, n_samples: int = 24, scale: float = 0.5) -> np.ndarray:
    import face_alignment

    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cuda", flip_input=False)
    w, h = video_size(src)
    dur = float(probe(src)["format"]["duration"])
    sw, sh = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    boxes = []
    for t in np.linspace(0.5, dur - 0.5, n_samples):
        frame = next(iter_frames(src, vf=f"scale={sw}:{sh}", size=(sw, sh), ss=float(t), t=0.2), None)
        if frame is None:
            continue
        dets = fa.face_detector.detect_from_image(frame[:, :, ::-1].copy())
        if len(dets) == 0:
            continue
        best = max(dets, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))
        boxes.append(np.array(best[:4]) / scale)
    if len(boxes) < n_samples // 2:
        raise RuntimeError(f"face found in only {len(boxes)}/{n_samples} sampled frames of {src}")
    return np.stack(boxes)


def ingest_take(name: str, src_rel: str, cfg: dict, audio_only: bool = False) -> dict:
    src = ROOT / src_rel
    out_dir = DATA / "processed" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = video_size(src)
    side = min(w, h)

    boxes = _face_boxes(src)
    cx = float(np.median((boxes[:, 0] + boxes[:, 2]) / 2))
    cy = float(np.median((boxes[:, 1] + boxes[:, 3]) / 2))
    face_w = float(np.median(boxes[:, 2] - boxes[:, 0]))
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - cfg["face_center_frac"] * side, 0, h - side))
    canvas, fps, sr = cfg["canvas"], cfg["fps"], cfg["sample_rate"]

    video = out_dir / "video.mp4"
    vf = f"crop={side}:{side}:{x0}:{y0},scale={canvas}:{canvas}:flags=lanczos,fps={fps}"
    if not audio_only:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-an", "-vf", vf,
             "-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p", str(video)])
    # Advance audio by the measured device latency; pad the tail so duration is unchanged.
    adv = float(cfg.get("audio_advance_s", 0.0))
    af = f"atrim=start={adv},asetpts=PTS-STARTPTS,apad=pad_dur={adv}"
    for rate, name_ in ((sr, "audio16k.wav"), (48000, "audio48k.wav")):
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-af", af, "-ar", str(rate),
             "-c:a", "pcm_s16le", str(out_dir / name_)])

    pv = probe(video)
    vs = pv["streams"][0]
    meta = {
        "take": name, "src": src_rel, "src_sha256_16": sha256_file(src),
        "src_size_wh": [w, h], "crop_xywh": [x0, y0, side, side], "canvas": canvas, "fps": fps,
        "n_frames": int(vs["nb_frames"]), "duration_s": float(pv["format"]["duration"]),
        "face_width_src_px": round(face_w, 1),
        "face_width_canvas_px": round(face_w * canvas / side, 1),
        "ffmpeg_vf": vf, "audio_advance_s": adv,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log.info(f"{name}: crop={meta['crop_xywh']} frames={meta['n_frames']} "
             f"face_w(canvas)={meta['face_width_canvas_px']}px")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    ap.add_argument("--audio-only", action="store_true", help="re-extract audio only (video/faces unchanged)")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    metas = {name: ingest_take(name, t["src"], cfg, args.audio_only) for name, t in cfg["takes"].items()}
    (DATA / "processed" / "ingest_summary.json").write_text(json.dumps(metas, indent=2))


if __name__ == "__main__":
    main()
