"""Per-frame 68-point landmarks, MuseTalk-v1.5 face boxes, temporal smoothing, mouth openness.

Replaces upstream's mmpose/DWPose dependency with `face_alignment` (FAN, same iBUG-68 layout).
The crop-box rule reproduces upstream `get_landmark_and_bbox` exactly:
  x1, x2 = min/max landmark x;  y2 = max landmark y (chin);
  y1 = lm[29].y - (y2 - lm[29].y)   (symmetric about the nose landmark), clamped at 0.
Upstream then adds `extra_margin` px below the chin at crop time (done in the avatar builder).

Usage: python -m talkinghead.data.faces [--takes identity speech30 free_talk]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..utils.common import DATA, get_logger
from ..utils.media import iter_frames

log = get_logger("faces")


class LandmarkDetector:
    def __init__(self, device: str = "cuda"):
        import face_alignment

        self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=device,
                                               flip_input=False)

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        rgb = frame_bgr[:, :, ::-1].copy()
        dets = self.fa.face_detector.detect_from_image(rgb)
        if len(dets) == 0:
            return None
        best = max(dets, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))
        lms = self.fa.get_landmarks_from_image(rgb, detected_faces=[best[:4]])
        return None if not lms else lms[0][:, :2].astype(np.float32)


def musetalk_box(lm: np.ndarray) -> np.ndarray:
    x1, x2 = lm[:, 0].min(), lm[:, 0].max()
    y2 = lm[:, 1].max()
    y1 = max(0.0, lm[29, 1] - (y2 - lm[29, 1]))
    return np.array([x1, y1, x2, y2], np.float32)


def mouth_openness(lm: np.ndarray) -> np.ndarray:
    """Inner-lip gap (mean of 3 vertical pairs) / face height (nose bridge 27 -> chin 8). Works on (..., 68, 2)."""
    gap = np.mean([np.linalg.norm(lm[..., a, :] - lm[..., b, :], axis=-1)
                   for a, b in ((61, 67), (62, 66), (63, 65))], axis=0)
    face_h = np.linalg.norm(lm[..., 8, :] - lm[..., 27, :], axis=-1)
    return gap / np.maximum(face_h, 1e-6)


def interpolate_missing(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linear interpolation over time for frames where detection failed."""
    if valid.all():
        return arr
    if not valid.any():
        raise RuntimeError("no face detected in any frame")
    idx = np.arange(len(arr))
    flat = arr.reshape(len(arr), -1).copy()
    for j in range(flat.shape[1]):
        flat[~valid, j] = np.interp(idx[~valid], idx[valid], flat[valid, j])
    return flat.reshape(arr.shape)


def track_take(take: str, det: LandmarkDetector, smooth_sigma: float = 1.0) -> dict:
    d = DATA / "processed" / take
    meta = json.loads((d / "meta.json").read_text())
    size = (meta["canvas"], meta["canvas"])
    lms, valid = [], []
    for fr in iter_frames(d / "video.mp4", size=size):
        lm = det(fr)
        valid.append(lm is not None)
        lms.append(lm if lm is not None else np.zeros((68, 2), np.float32))
    lms_a, valid_a = np.stack(lms), np.array(valid)
    lms_a = interpolate_missing(lms_a, valid_a)
    boxes_raw = np.stack([musetalk_box(l) for l in lms_a])
    # Zero-phase Gaussian smoothing of the crop box only (offline avatar prep; never smooths the mouth).
    boxes_smooth = gaussian_filter1d(boxes_raw, sigma=smooth_sigma, axis=0, mode="nearest")
    mo = mouth_openness(lms_a)
    np.savez_compressed(d / "faces.npz", landmarks=lms_a, valid=valid_a, boxes_raw=boxes_raw,
                        boxes_smooth=boxes_smooth, mouth_open=mo)
    jitter = np.abs(np.diff(boxes_raw, axis=0)).mean(axis=0)
    stats = {
        "take": take, "frames": int(len(lms_a)), "detect_rate": float(valid_a.mean()),
        "missing_frames": int((~valid_a).sum()),
        "box_wh_median": [float(np.median(boxes_raw[:, 2] - boxes_raw[:, 0])),
                          float(np.median(boxes_raw[:, 3] - boxes_raw[:, 1]))],
        "box_jitter_px_per_frame_raw": [round(float(v), 2) for v in jitter],
        "box_jitter_px_per_frame_smooth": [round(float(v), 2) for v in
                                           np.abs(np.diff(boxes_smooth, axis=0)).mean(axis=0)],
        "mouth_open_p10_p50_p90": [round(float(v), 4) for v in np.percentile(mo, [10, 50, 90])],
    }
    (d / "faces_stats.json").write_text(json.dumps(stats, indent=2))
    log.info(json.dumps(stats))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", nargs="+", default=["identity", "speech30", "free_talk"])
    ap.add_argument("--smooth-sigma", type=float, default=1.0)
    args = ap.parse_args()
    det = LandmarkDetector()
    for t in args.takes:
        track_take(t, det, args.smooth_sigma)


if __name__ == "__main__":
    main()
