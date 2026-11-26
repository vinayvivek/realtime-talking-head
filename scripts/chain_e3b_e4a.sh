#!/usr/bin/env bash
# Day-2 chain: E3b (TAESD baseline) -> E4a (LoRA). One GPU job at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python scripts/run_experiment.py --from-registry E3b
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src .venv/bin/python -m talkinghead.train.train_lora --run-id E4a
