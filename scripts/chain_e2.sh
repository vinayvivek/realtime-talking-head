#!/usr/bin/env bash
# Waits for the E4a trainer to exit, then runs the E2 one-variable experiments (each vs E3b). One GPU job at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "train_lora --run-id E4a" > /dev/null; do sleep 20; done
.venv/bin/python scripts/run_experiment.py --from-registry E2a
.venv/bin/python scripts/run_experiment.py --from-registry E2c
