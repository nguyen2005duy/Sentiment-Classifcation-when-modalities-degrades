#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u research/experiments/rank_loss.py 2>&1 | tee experiments/logs/rank_loss.log
python -u research/experiments/noise_train.py --rank 2>&1 | tee experiments/logs/rank_train.log
python -u research/experiments/rank_analyze.py 2>&1 | tee experiments/logs/rank_analyze.log
bash research/experiments/probe_run.sh rank
