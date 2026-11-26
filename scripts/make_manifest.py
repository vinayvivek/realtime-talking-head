"""Write data/manifest.json: a versioned, hash-pinned description of the dataset every experiment uses.

Dataset versions:
  D1  raw ingestion (720x720, 25 fps, 16 kHz)                         -- superseded, no logged runs use it
  D2  D1 + audio advanced 120 ms (E0.5 phone-latency correction)       -- all logged runs

Usage: python scripts/make_manifest.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from talkinghead.utils.common import load_yaml  # noqa: E402


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()[:16]


def main() -> None:
    cfg = load_yaml(ROOT / "configs" / "data.yaml")
    takes = {}
    for name, t in cfg["takes"].items():
        d = ROOT / "data" / "processed" / name
        meta = json.loads((d / "meta.json").read_text())
        takes[name] = {"raw": t["src"], "raw_sha256_16": sha(ROOT / t["src"]),
                       "video_sha256_16": sha(d / "video.mp4"), "audio16k_sha256_16": sha(d / "audio16k.wav"),
                       "faces_sha256_16": sha(d / "faces.npz"), "frames": meta["n_frames"],
                       "crop_xywh": meta["crop_xywh"], "audio_advance_s": meta.get("audio_advance_s", 0.0)}
    splits = {k: [{**s, "frames": int(round((s["end"] - s["start"]) * cfg["fps"]))} for s in v]
              for k, v in cfg["splits"].items()}
    manifest = {
        "dataset_version": "D2",
        "history": {"D1": "raw ingestion, superseded (no logged runs)",
                    "D2": "audio advanced 120 ms after E0.5 found a fixed -3 frame phone A/V offset"},
        "canvas": cfg["canvas"], "fps": cfg["fps"], "sample_rate": cfg["sample_rate"],
        "audio_advance_s": cfg["audio_advance_s"], "takes": takes, "splits": splits,
        "training_cache": {"path": "cache/identity_v1.pt", "sha256_16": sha(ROOT / "cache" / "identity_v1.pt"),
                           "built_from": "D2"} if (ROOT / "cache" / "identity_v1.pt").exists() else None,
    }
    (ROOT / "data" / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k in ("dataset_version", "training_cache")}, indent=2))


if __name__ == "__main__":
    main()
