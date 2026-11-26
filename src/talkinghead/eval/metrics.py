"""Evaluation metrics.

  lse(videos)          LSE-D / LSE-C via SyncNet, executed in the isolated .venv-eval (scripts/syncnet_score.py)
  IdentityScorer       ArcFace (InsightFace buffalo_l) cosine similarity to a reference embedding built from the
                       identity TRAIN split (never from the clip being scored). Weights: non-commercial research.
  recon_metrics        PSNR / SSIM (full canvas) and LPIPS (full + mouth crop) vs ground-truth frames.
                       Only valid in `recon` mode where a pixel-aligned GT exists.
  mouth_motion         landmark-based mouth openness of a generated video (idle / silence checks, temporal stats)
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from ..utils.common import DATA, ROOT, get_logger
from ..utils.media import iter_frames

log = get_logger("metrics")
EVAL_PY = ROOT / ".venv-eval" / "bin" / "python"


def lse(videos: list[str | Path], timeout_per_video_s: float = 180.0) -> list[dict]:
    """Healthy runs take ~20 s per 30 s clip; the timeout turns a GPU hang into a fast, visible failure."""
    p = subprocess.run([str(EVAL_PY), str(ROOT / "scripts" / "syncnet_score.py"), *map(str, videos)],
                       capture_output=True, text=True, timeout=timeout_per_video_s * max(1, len(videos)))
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2000:])
    res = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    for r in res:
        if "error" in r:
            log.warning(f"LSE failed for {r['video']}: {r['error']}")
    return res


def preload_cuda_libs_for_onnxruntime() -> None:
    """ORT's CUDA EP needs CUDA 12 + cuDNN 9 shared libs; they ship inside the torch wheels (site-packages/nvidia)
    but are not on the loader path, so ORT silently falls back to CPU. Preload them with RTLD_GLOBAL."""
    import ctypes
    import glob
    import os

    import nvidia  # namespace package installed by the torch cu12 wheels

    for base in nvidia.__path__:
        for pat in ("cuda_runtime/lib/libcudart.so.*", "cublas/lib/libcublasLt.so.*", "cublas/lib/libcublas.so.*",
                    "cudnn/lib/libcudnn*.so.*", "cufft/lib/libcufft.so.*", "curand/lib/libcurand.so.*"):
            for lib in sorted(glob.glob(os.path.join(base, pat))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


class IdentityScorer:
    def __init__(self, ref_take: str = "identity", ref_range_s: tuple[float, float] = (17.4, 97.0),
                 stride: int = 10, fps: int = 25):
        preload_cuda_libs_for_onnxruntime()
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        self.providers = self.app.models["recognition"].session.get_providers()
        if "CUDAExecutionProvider" not in self.providers:
            log.warning(f"ArcFace running on {self.providers} (slow)")
        cache = DATA / "processed" / ref_take / "arcface_ref.npy"
        if cache.exists():
            self.ref = np.load(cache)
        else:
            i0, i1 = int(ref_range_s[0] * fps), int(ref_range_s[1] * fps)
            embs = []
            for k, fr in enumerate(iter_frames(DATA / "processed" / ref_take / "video.mp4")):
                if k >= i1:
                    break
                if k >= i0 and (k - i0) % stride == 0 and (e := self.embed(fr)) is not None:
                    embs.append(e)
            ref = np.mean(embs, axis=0)
            self.ref = ref / np.linalg.norm(ref)
            np.save(cache, self.ref)
            log.info(f"ArcFace reference built from {len(embs)} train frames")

    def embed(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        faces = self.app.get(frame_bgr)
        if not faces:
            return None
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return f.normed_embedding

    def score_video(self, path: str | Path, stride: int = 5) -> dict:
        sims, missed = [], 0
        for k, fr in enumerate(iter_frames(path)):
            if k % stride:
                continue
            e = self.embed(fr)
            if e is None:
                missed += 1
                continue
            sims.append(float(e @ self.ref))
        s = np.array(sims)
        return {"id_cos": float(s.mean()), "id_cos_p05": float(np.percentile(s, 5)),
                "id_cos_std": float(s.std()), "id_frames": len(s), "id_missed": missed}


def _mouth_box(lm: np.ndarray, pad: float = 0.25) -> tuple[int, int, int, int]:
    m = lm[48:68]
    x0, y0 = m.min(0)
    x1, y1 = m.max(0)
    w, h = x1 - x0, y1 - y0
    s = max(w, h) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2)


def recon_metrics(gen_path: str | Path, gt_take: str, gt_start_s: float, fps: int = 25,
                  device: str = "cuda") -> dict:
    """Frame-aligned comparison of a recon-mode output with the GT take window."""
    import lpips
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    lms = np.load(DATA / "processed" / gt_take / "faces.npz")["landmarks"]
    i0 = int(round(gt_start_s * fps))
    gt_iter = iter_frames(DATA / "processed" / gt_take / "video.mp4")
    for _ in range(i0):
        next(gt_iter)

    def to_t(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(device)

    ps, ss, lp, lpm = [], [], [], []
    for k, (g, t) in enumerate(zip(iter_frames(gen_path), gt_iter)):
        ps.append(peak_signal_noise_ratio(t, g, data_range=255))
        ss.append(structural_similarity(t, g, channel_axis=2, data_range=255))
        x0, y0, x1, y1 = _mouth_box(lms[i0 + k])
        with torch.no_grad():
            lp.append(float(net(to_t(g), to_t(t))))
            lpm.append(float(net(to_t(np.ascontiguousarray(g[y0:y1, x0:x1])),
                                 to_t(np.ascontiguousarray(t[y0:y1, x0:x1])))))
    return {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)), "lpips": float(np.mean(lp)),
            "lpips_mouth": float(np.mean(lpm)), "recon_frames": len(ps)}


def mouth_motion(path: str | Path, det=None) -> np.ndarray:
    """Per-frame mouth openness of a video (uses FAN landmarks)."""
    from ..data.faces import LandmarkDetector, mouth_openness

    det = det or LandmarkDetector()
    vals = []
    for fr in iter_frames(path):
        lm = det(fr)
        vals.append(np.nan if lm is None else float(mouth_openness(lm)))
    return np.array(vals)
