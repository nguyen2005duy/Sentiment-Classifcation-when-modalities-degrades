#!/usr/bin/env bash
set -euo pipefail

PROJ="/mnt/data/duy-nguyen/additional_data/wav_transcript"
PY="/home/dev-23/miniconda3/bin/python"
cd "$PROJ"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p experiments/logs

echo "[1/2] Extracting visible upper-face micro-expressions + realistic masked FER-ViT on RTX 4090..."
"$PY" -u experiments/extract_micro_fer_gpu.py --workers 8 --chunk 32 \
  2>&1 | tee experiments/logs/extract_micro_fer_gpu.log

echo "[2/2] Benchmarking 6 masked-sentiment training methods + upper-micro ablation on RTX 4090..."
"$PY" -u experiments/train_sent_methods_gpu.py --seeds 42 43 44 --epochs 40 \
  2>&1 | tee experiments/logs/train_sent_methods_gpu.log

echo "DONE! Report: experiments/results/sent_methods_gpu.md"
