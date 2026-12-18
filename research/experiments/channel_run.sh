#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u research/experiments/noise_train.py --channel 2>&1|tee experiments/logs/channel_train.log
python -u research/experiments/channel_analyze.py 2>&1|tee experiments/logs/channel_analyze.log
