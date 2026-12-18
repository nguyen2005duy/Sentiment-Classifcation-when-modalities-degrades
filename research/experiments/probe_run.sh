#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in filters analyze; do
  python -u research/experiments/shared_$stage.py --"$1" 2>&1|tee experiments/logs/probe_"$1"_$stage.log
done
