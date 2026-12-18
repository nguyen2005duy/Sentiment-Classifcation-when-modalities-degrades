#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while tmux has-session -t '=noise_train' 2>/dev/null; do sleep 3; done
for stage in train analyze; do
  python -u research/experiments/noise_$stage.py --exact 2>&1 | tee experiments/logs/exact_$stage.log
done
