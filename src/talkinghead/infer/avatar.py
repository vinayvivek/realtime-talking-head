"""Avatar = everything precomputable about the base frames, so runtime only does UNet + decode + paste.

For each base frame i:
  box[i]       MuseTalk-v1.5 face box (+extra_margin below chin), int, canvas coords
  crop[i]      256x256 lanczos-resized face crop (input to the VAE)
  latent[i]    (8,32,32) = [masked crop | reference crop]
  region[i]    expanded (1.5x) blend region, clipped to canvas
  alpha[i]     uint8 feathered mask over region (face-parsing "jaw" mode, upper half removed)

Blending reproduces upstream `blending.get_image` (offline) semantics in numpy, region-only.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from ..utils.common import DATA, MODELS, MUSETALK_DIR, get_logger
from ..utils.media import iter_frames

log = get_logger("avatar")


def _face_parser(cheek: int = 90):
    sys.path.insert(0, str(MUSETALK_DIR))
    from musetalk.utils.face_parsing import FaceParsing  # noqa: E402

    from musetalk.utils.face_parsing.model import BiSeNet  # noqa: E402

    class _FP(FaceParsing):
        def model_init(self, resnet_path=str(MODELS / "face-parse-bisent" / "resnet18-5c106cde.pth"),
                       model_pth=str(MODELS / "face-parse-bisent" / "79999_iter.pth")):
            import warnings

            # Upstream's ResNet-18 constructor calls torch.load() without weights_only (third-party code, not
            # modified). Those ImageNet weights are overwritten by the BiSeNet checkpoint below, so only that
            # specific FutureWarning is silenced, and only around this constructor.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning, message=r".*weights_only=False.*")
                net = BiSeNet(resnet_path)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            net.load_state_dict(torch.load(model_pth, map_location=dev, weights_only=True))
            return net.to(dev).eval()

    return _FP(left_cheek_width=cheek, right_cheek_width=cheek)


def expanded_box(box: np.ndarray, expand: float = 1.5) -> np.ndarray:
    """Upstream get_crop_box: square of side max(w,h)*expand centred on the box (may exceed canvas)."""
    x, y, x1, y1 = box
    xc, yc = (x + x1) // 2, (y + y1) // 2
    s = int(max(x1 - x, y1 - y) // 2 * expand)
    return np.array([xc - s, yc - s, xc + s, yc + s])


def blend_mask(fp, frame: np.ndarray, box: np.ndarray, mode: str = "jaw", upper_ratio: float = 0.5,
               blur_frac: float = 0.05, expand: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Return (alpha uint8 over the canvas-clipped region, region [x0,y0,x1,y1])."""
    from PIL import Image

    H, W = frame.shape[:2]
    cb = expanded_box(box, expand)
    big = Image.fromarray(frame[:, :, ::-1]).crop(tuple(int(v) for v in cb))  # PIL pads outside with black
    seg = fp(big, mode=mode).resize(big.size)
    x, y, x1, y1 = box
    xs, ys = cb[0], cb[1]
    small = np.array(seg)[y - ys: y1 - ys, x - xs: x1 - xs]
    m = np.zeros((big.size[1], big.size[0]), np.uint8)
    m[y - ys: y1 - ys, x - xs: x1 - xs] = small
    top = int(m.shape[0] * upper_ratio)
    m[:top] = 0
    k = int(blur_frac * m.shape[0] // 2 * 2) + 1
    m = cv2.GaussianBlur(m, (k, k), 0)
    # clip region to canvas
    rx0, ry0, rx1, ry1 = max(cb[0], 0), max(cb[1], 0), min(cb[2], W), min(cb[3], H)
    alpha = m[ry0 - cb[1]: ry1 - cb[1], rx0 - cb[0]: rx1 - cb[0]]
    return alpha, np.array([rx0, ry0, rx1, ry1])


def paste(base: np.ndarray, face256: np.ndarray, box: np.ndarray, alpha: np.ndarray,
          region: np.ndarray) -> np.ndarray:
    """Resize generated 256 face into `box`, then alpha-blend inside `region`. Returns a new frame."""
    x, y, x1, y1 = box
    out = base.copy()
    rx0, ry0, rx1, ry1 = region
    face_layer = out[ry0:ry1, rx0:rx1].copy()
    face = cv2.resize(face256, (x1 - x, y1 - y), interpolation=cv2.INTER_LINEAR)
    face_layer[y - ry0: y1 - ry0, x - rx0: x1 - rx0] = face
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    out[ry0:ry1, rx0:rx1] = (face_layer * a + out[ry0:ry1, rx0:rx1] * (1 - a)).astype(np.uint8)
    return out


@dataclass
class Avatar:
    frames: np.ndarray                  # (N, H, W, 3) BGR base frames
    boxes: np.ndarray                   # (N, 4) int
    crops: np.ndarray                   # (N, 256, 256, 3)
    latents: torch.Tensor | None        # (N, 8, 32, 32)
    alphas: list = field(default_factory=list)
    regions: np.ndarray | None = None
    src: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.frames)

    def cycle_index(self, i: int) -> int:
        """Ping-pong over base frames (upstream frame_list + frame_list[::-1]) -> no jump at loop end."""
        n = len(self.frames)
        j = i % (2 * n)
        return j if j < n else 2 * n - 1 - j

    def compose(self, i: int, face256: np.ndarray) -> np.ndarray:
        k = self.cycle_index(i)
        return paste(self.frames[k], face256, self.boxes[k], self.alphas[k], self.regions[k])

    # ---- fast path (streaming): blend only where alpha > 0, precomputed float alpha -------------------------
    def prepare_fast(self) -> None:
        self._fast = []
        for k in range(len(self.frames)):
            a, (rx0, ry0, rx1, ry1) = self.alphas[k], self.regions[k]
            ys, xs = np.nonzero(a)
            ty0, ty1, tx0, tx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            af = (a[ty0:ty1, tx0:tx1].astype(np.float32) / 255.0)[..., None]
            self._fast.append(((ry0 + ty0, ry0 + ty1, rx0 + tx0, rx0 + tx1), af))

    def compose_fast(self, i: int, face256: np.ndarray | None, mix: float = 1.0) -> np.ndarray:
        """Same result as `compose` (within rounding). face256=None or mix=0 -> untouched base frame (idle)."""
        k = self.cycle_index(i)
        base = self.frames[k]
        if face256 is None or mix <= 0.0:
            return base.copy()
        (y0, y1, x0, x1), af = self._fast[k]
        bx, by, bx1, by1 = self.boxes[k]
        face = cv2.resize(face256, (bx1 - bx, by1 - by), interpolation=cv2.INTER_LINEAR)
        layer = base[y0:y1, x0:x1].astype(np.float32)
        # face box may not cover the whole alpha bbox: start from base, paste face where it overlaps
        src = layer.copy()
        oy0, oy1 = max(y0, by), min(y1, by1)
        ox0, ox1 = max(x0, bx), min(x1, bx1)
        src[oy0 - y0: oy1 - y0, ox0 - x0: ox1 - x0] = face[oy0 - by: oy1 - by, ox0 - bx: ox1 - bx]
        a = af * mix if mix < 1.0 else af
        out = base.copy()
        out[y0:y1, x0:x1] = (layer + (src - layer) * a).astype(np.uint8)
        return out


def load_segment(take: str, start: float, end: float, fps: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """Frames [start,end) of a processed take + their smoothed face boxes."""
    d = DATA / "processed" / take
    faces = np.load(d / "faces.npz")
    i0, i1 = int(round(start * fps)), int(round(end * fps))
    i1 = min(i1, len(faces["boxes_smooth"]))
    frames = []
    # Sequential decode + skip (frame-exact; input seeking can be off by one frame).
    for k, fr in enumerate(iter_frames(d / "video.mp4")):
        if k >= i1:
            break
        if k >= i0:
            frames.append(fr)
    return np.stack(frames), faces["boxes_smooth"][i0:i1]


def crop_faces(frames: np.ndarray, boxes_f: np.ndarray, extra_margin: int = 10) -> tuple[np.ndarray, np.ndarray]:
    H = frames.shape[1]
    boxes = np.round(boxes_f).astype(int)
    boxes[:, 3] = np.minimum(boxes[:, 3] + extra_margin, H)
    crops = np.stack([cv2.resize(f[y:y1, x:x1], (256, 256), interpolation=cv2.INTER_LANCZOS4)
                      for f, (x, y, x1, y1) in zip(frames, boxes)])
    return crops, boxes


def build_avatar(frames: np.ndarray, boxes_f: np.ndarray, model, refs: np.ndarray | None = None,
                 extra_margin: int = 10, parsing_mode: str = "jaw", blur_frac: float = 0.05,
                 cheek: int = 90, src: dict | None = None) -> Avatar:
    """`refs`: optional (N,256,256,3) reference crops (default: the crops themselves, as upstream)."""
    crops, boxes = crop_faces(frames, boxes_f, extra_margin)
    latents = model.encode_avatar(crops, refs)
    fp = _face_parser(cheek)
    alphas, regions = [], []
    for f, b in zip(frames, boxes):
        a, r = blend_mask(fp, f, b, mode=parsing_mode, blur_frac=blur_frac)
        alphas.append(a)
        regions.append(r)
    del fp
    torch.cuda.empty_cache()
    log.info(f"avatar built: {len(frames)} frames, latents {tuple(latents.shape)}")
    return Avatar(frames, boxes, crops, latents, alphas, np.stack(regions), src or {})
