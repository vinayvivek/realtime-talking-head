"""Video/audio I/O built on ffmpeg pipes (rotation-safe, no temp PNG dumps)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf

from .common import run


def probe(path: str | Path) -> dict:
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]).stdout
    return json.loads(out)


def video_size(path: str | Path) -> tuple[int, int]:
    """Display size (after rotation metadata is applied)."""
    s = next(st for st in probe(path)["streams"] if st["codec_type"] == "video")
    w, h = int(s["width"]), int(s["height"])
    rot = 0
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"])
    rot = rot or int(s.get("tags", {}).get("rotate", 0))
    return (h, w) if abs(rot) % 180 == 90 else (w, h)


def iter_frames(path: str | Path, vf: str | None = None, size: tuple[int, int] | None = None,
                ss: float | None = None, t: float | None = None) -> Iterator[np.ndarray]:
    """Yield BGR uint8 frames decoded by ffmpeg (autorotate on). `size` is (w, h) after `vf`."""
    if size is None:
        if vf:
            raise ValueError("size must be given when vf changes geometry")
        size = video_size(path)
    w, h = size
    cmd = ["ffmpeg", "-v", "error"]
    if ss is not None:
        cmd += ["-ss", f"{ss:.3f}"]
    cmd += ["-i", str(path)]
    if t is not None:
        cmd += ["-t", f"{t:.3f}"]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    n = w * h * 3
    try:
        assert p.stdout is not None
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()  # type: ignore[union-attr]
        p.wait()


def read_frames(path: str | Path, **kw) -> np.ndarray:
    return np.stack(list(iter_frames(path, **kw)))


class VideoWriter:
    """Pipe BGR frames to ffmpeg (libx264 CRF 16 by default; NVENC optional)."""

    def __init__(self, path: str | Path, size: tuple[int, int], fps: float = 25.0,
                 crf: int = 16, nvenc: bool = False):
        w, h = size
        enc = (["-c:v", "h264_nvenc", "-preset", "p5", "-cq", str(crf)] if nvenc
               else ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf)])
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *enc, "-pix_fmt", "yuv420p", str(path)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.size = size

    def write(self, frame: np.ndarray) -> None:
        assert frame.shape[1] == self.size[0] and frame.shape[0] == self.size[1], frame.shape
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())  # type: ignore[union-attr]

    def close(self) -> None:
        self.p.stdin.close()  # type: ignore[union-attr]
        if self.p.wait() != 0:
            raise RuntimeError(self.p.stderr.read().decode()[-2000:])  # type: ignore[union-attr]


def mux_audio(video: str | Path, audio: str | Path, out: str | Path) -> None:
    """Mux audio onto video; output is cut to the shorter stream."""
    run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(audio),
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-shortest", str(out)])


def load_wav(path: str | Path, sr: int = 16000) -> np.ndarray:
    x, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if file_sr != sr:
        import librosa

        x = librosa.resample(x, orig_sr=file_sr, target_sr=sr)
    return x.astype(np.float32)
