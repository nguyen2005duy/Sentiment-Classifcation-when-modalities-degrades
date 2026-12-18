#!/usr/bin/env bash
set -euo pipefail

PROJ="/mnt/data/duy-nguyen/additional_data/wav_transcript"
PY="/home/dev-23/miniconda3/bin/python"
cd "$PROJ"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p experiments/logs

echo "=== [1/3] 30k Semi-Supervised Noisy-Student Self-Training ==="
"$PY" -u experiments/train_noisy_student_30k_gpu.py --seeds 42 43 44 --epochs 35 --conf-thresh 0.80 \
  2>&1 | tee experiments/logs/noisy_student_30k.log

echo "=== [2/3] OpenAI CLIP-ViT-L/14 & Google SigLIP-Base ==="
"$PY" -u experiments/eval_clip_siglip_masked_gpu.py \
  2>&1 | tee experiments/logs/eval_clip_siglip.log

echo "=== [3/3] Qwen2.5-VL-3B-Instruct (4-bit VLM) ==="
"$PY" -u experiments/eval_qwen25vl_zeroshot_gpu.py --n-per-ds 150 \
  2>&1 | tee experiments/logs/eval_qwen25vl.log

echo "=== ALL 3 BENCHMARKS COMPLETE ==="
echo "Reports:"
echo "  - experiments/results/noisy_student_30k.md"
echo "  - experiments/results/vlm_clip_siglip.md"
echo "  - experiments/results/vlm_qwen25vl_zeroshot.md"
