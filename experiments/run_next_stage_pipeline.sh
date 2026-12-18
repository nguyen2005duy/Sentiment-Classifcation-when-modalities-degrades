#!/usr/bin/env bash
set -euo pipefail

PROJ="/mnt/data/duy-nguyen/additional_data/wav_transcript"
cd "$PROJ"
source speech/bin/activate

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p experiments/logs

echo "[1/3] Resuming upper-face 96/224 extraction on remaining near-frontal clips..."
python -u experiments/extract_upperface_fast.py \
  --manifest unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv \
  --root unified_multimodal_emotion_v2 \
  --out experiments/features_upperface_fast \
  --workers 8 \
  2>&1 | tee experiments/logs/upperface_resume.log

echo "[2/3] Running 7-class deep masked-emotion training (MiniLM + wav2vec2 + upper224 + KD)..."
python -u experiments/train_7class_deep_masked.py --seeds 42 43 44 --epochs 35 --threads 8 \
  2>&1 | tee experiments/logs/train_7class_deep_masked.log

echo "[3/3] Running masked-face robust sentiment training & stress tests..."
python -u experiments/train_sent_masked_robust.py --seeds 42 43 44 --epochs 35 --threads 8 \
  2>&1 | tee experiments/logs/train_sent_masked_robust.log

echo "Pipeline complete! Reports written to:"
echo "  - experiments/results/7class_deep_masked.md"
echo "  - experiments/results/sent_masked_robust.md"
