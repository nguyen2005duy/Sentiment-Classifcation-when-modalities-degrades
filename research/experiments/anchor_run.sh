#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in "$@"; do
  if [[ "$stage" == probe ]]; then bash research/experiments/probe_run.sh anchor; continue; fi
  nice -n 5 python -u research/experiments/anchor_$stage.py 2>&1|tee experiments/logs/anchor_$stage.log
done
