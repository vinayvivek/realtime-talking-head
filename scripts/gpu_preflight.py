"""Fail fast (with a clear message) if another process is already using the GPU.

The 6 GB laptop GPU cannot host the demo server and an offline render/benchmark at the same time; without this
check the second job dies minutes later with a CUDA OOM traceback.
Usage: python scripts/gpu_preflight.py   (exit 0 = GPU free, 1 = busy)
"""
from __future__ import annotations

import subprocess
import sys

out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                     capture_output=True, text=True).stdout.strip()
busy = [line.split(", ") for line in out.splitlines() if line.strip()]
if busy:
    print("GPU is busy - stop these processes first (e.g. Ctrl+C a running `make serve`):", file=sys.stderr)
    for pid, mem in busy:
        cmd = subprocess.run(["ps", "-o", "cmd=", "-p", pid], capture_output=True, text=True).stdout.strip()
        print(f"  pid {pid}  {mem} MiB  {cmd[:100]}", file=sys.stderr)
    sys.exit(1)
print("GPU free")
