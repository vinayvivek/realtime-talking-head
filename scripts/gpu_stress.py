"""Reproduce the workload pattern that preceded both Xid 31 incidents, and check the kernel log afterwards.

Pattern: (a) heavy GPU work, (b) an idle gap long enough for runtime power management to act, (c) a fresh
large host->device weight load + compute (new model in-process, or a new process), repeated.
Each cycle runs in a FRESH subprocess (new CUDA context), like the eval/scorer subprocesses did.

Usage: python scripts/gpu_stress.py --cycles 12 --idle-s 20
Exit code 0 = no hang and no new Xid; 1 = failure (details printed).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

CHILD = r"""
import time, torch
t0 = time.time()
x = torch.randn(64, 1024, 1024)                       # 256 MB host tensor
for _ in range(4):
    y = x.cuda(non_blocking=False)                    # H2D copy (copy engine)
    w = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    for _ in range(50):
        w = (w @ w).clamp_(-1, 1)
    z = y.sum().item()                                # D2H copy
    del y
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
print(f"ok {time.time() - t0:.1f}s")
"""


def xid_lines() -> list[str]:
    p = subprocess.run(["journalctl", "-k", "-b", "--no-pager"], capture_output=True, text=True)
    return [line for line in p.stdout.splitlines() if "Xid" in line and "NVRM" in line]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=12)
    ap.add_argument("--idle-s", type=float, default=20.0)
    ap.add_argument("--timeout-s", type=float, default=120.0)
    args = ap.parse_args()
    before = set(xid_lines())
    for c in range(args.cycles):
        t = time.time()
        try:
            p = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, timeout=args.timeout_s)
        except subprocess.TimeoutExpired:
            print(f"cycle {c}: HANG (> {args.timeout_s}s)")
            return 1
        new = set(xid_lines()) - before
        print(f"cycle {c}: rc={p.returncode} {p.stdout.strip() or p.stderr.strip()[-200:]} "
              f"wall={time.time() - t:.1f}s new_xid={len(new)}", flush=True)
        if p.returncode != 0 or new:
            for line in sorted(new):
                print("  ", line)
            return 1
        time.sleep(args.idle_s)  # idle gap: lets runtime power management act if enabled
    print("PASS: no hang, no new Xid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
