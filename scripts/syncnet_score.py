"""LSE-D / LSE-C scorer. Runs INSIDE the isolated `.venv-eval` (syncnet_python deps).

Protocol = Wav2Lip `evaluation/scores_LSE` (the de-facto standard in lip-sync papers):
  run_pipeline.py (S3FD face track -> 224px crops at 25 fps) -> SyncNet v2 over +-15 frame shifts.
  LSE-D = min over shifts of the mean audio-visual embedding distance   (lower is better)
  LSE-C = median(mean distance) - LSE-D                                  (higher is better)
Differences from Wav2Lip's copy: we use upstream SyncNetInstance (list-argv subprocess; Wav2Lip's
uses shell=True, which breaks on paths containing '&'), and compute LSE-D from the returned distance
matrix exactly as Wav2Lip's `SyncNetInstance_calc_scores.py` does. Multiple face tracks are combined
with a frame-count-weighted mean (Wav2Lip averages per-track lines).

Usage: .venv-eval/bin/python scripts/syncnet_score.py VIDEO [VIDEO ...]   -> one JSON line per video
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

SYNC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "syncnet_python")
sys.path.insert(0, SYNC_DIR)
logging.disable(logging.INFO)

from SyncNetInstance import SyncNetInstance  # noqa: E402


def score(model: SyncNetInstance, video: str, vshift: int = 15, keep: bool = False) -> dict:
    work = tempfile.mkdtemp(prefix="lse_")
    ref = "v"
    try:
        p = subprocess.run([sys.executable, "run_pipeline.py", "--videofile", os.path.abspath(video),
                            "--reference", ref, "--data_dir", work, "--overwrite"],
                           cwd=SYNC_DIR, capture_output=True, text=True)
        if p.returncode != 0:
            return {"video": video, "error": p.stderr[-800:]}
        tracks = sorted(glob.glob(os.path.join(work, "pycrop", ref, "0*.avi")))
        if not tracks:
            return {"video": video, "error": "no face track found"}
        opt = SimpleNamespace(tmp_dir=os.path.join(work, "pytmp"), reference=ref, batch_size=20, vshift=vshift)
        per = []
        for t in tracks:
            offset, conf, dists = model.evaluate(opt, videofile=t)
            mdist = dists.mean(axis=0)  # (n_frames, 2*vshift+1) -> mean over frames per shift
            per.append({"frames": int(dists.shape[0]), "lse_d": float(mdist.min()), "lse_c": float(conf),
                        "offset": int(offset)})
        w = np.array([q["frames"] for q in per], float)
        return {"video": video, "lse_d": float(np.average([q["lse_d"] for q in per], weights=w)),
                "lse_c": float(np.average([q["lse_c"] for q in per], weights=w)),
                "offset": per[int(np.argmax(w))]["offset"], "tracks": per}
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--vshift", type=int, default=15)
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    model = SyncNetInstance()
    model.loadParameters(os.path.join(SYNC_DIR, "data", "syncnet_v2.model"))
    for v in args.videos:
        print(json.dumps(score(model, v, args.vshift)), flush=True)


if __name__ == "__main__":
    main()
