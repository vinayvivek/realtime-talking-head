#!/usr/bin/env bash
# Before/after evaluation (one GPU job at a time).
set -euo pipefail
cd "$(dirname "$0")/.."
for e in E4.before E4a.po0 E4a.po2; do .venv/bin/python scripts/run_experiment.py --from-registry "$e"; done
