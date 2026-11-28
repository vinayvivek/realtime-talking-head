"""Fail fast (with a clear message) if the GPU does not have enough free memory for the next job.

Sharing the GPU is fine (screen recorder, browser, video player): the check is on *free memory*, not on whether
other processes exist. What it prevents is starting a second model job that cannot fit - e.g. `make run` while
`make serve` is running on the 6 GB laptop GPU - which would otherwise die minutes later with a CUDA OOM traceback.

Usage: python scripts/gpu_preflight.py [--need-gb 3.2]   (exit 0 = OK, 1 = not enough free memory)
"""
from __future__ import annotations

import argparse
import subprocess
import sys


def smi(query: str, kind: str = "gpu") -> list[list[str]]:
    flag = f"--query-{kind}={query}"
    out = subprocess.run(["nvidia-smi", flag, "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return [[c.strip() for c in line.split(",")] for line in out.stdout.strip().splitlines() if line.strip()]


def proc_name(pid: str) -> str:
    cmd = subprocess.run(["ps", "-o", "cmd=", "-p", pid], capture_output=True, text=True).stdout.strip()
    return cmd[:100] or "?"


def main() -> None:
    ap = argparse.ArgumentParser()
    # measured: offline render peaks at ~2.5 GB allocated (+ CUDA context), demo server holds ~2.3 GB
    ap.add_argument("--need-gb", type=float, default=3.2)
    args = ap.parse_args()
    try:
        total, free = (float(v) / 1024 for v in smi("memory.total,memory.free")[0])
    except (IndexError, ValueError):
        print("GPU check skipped (nvidia-smi unavailable)", file=sys.stderr)
        return
    apps = [(pid, mem, proc_name(pid)) for pid, mem in smi("pid,used_memory", "compute-apps")]
    own = [a for a in apps if "talkinghead" in a[2] or "scripts/" in a[2]]
    if free < args.need_gb:
        print(f"Not enough free GPU memory: {free:.1f} GB free of {total:.1f} GB, this job needs ~{args.need_gb:.1f} GB.",
              file=sys.stderr)
        for pid, mem, cmd in apps:
            print(f"  pid {pid}  {mem} MiB  {cmd}", file=sys.stderr)
        if own:
            print("Stop the other talking-head job first (e.g. Ctrl+C the running `make serve`).", file=sys.stderr)
        sys.exit(1)
    others = ", ".join(f"{c.split()[0].rsplit('/', 1)[-1]} {m} MiB" for _, m, c in apps)
    print(f"GPU ok: {free:.1f} GB free" + (f" (shared with {others})" if others else ""))
    if own:
        print("Note: another talking-head job is running on this GPU; timings will be lower than reported.")


if __name__ == "__main__":
    main()
