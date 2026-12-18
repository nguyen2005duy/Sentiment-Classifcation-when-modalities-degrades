#!/usr/bin/env bash
set -eu
for mode in audio decode; do
  count=4
  if [[ "$mode" == decode ]]; then count=2; fi
  for ((i=0;i<count;i++)); do
    name="shared_${mode}_$i"
    tmux new-session -d -s "$name" "set -o pipefail; export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u research/experiments/shared_features.py $mode $i $count 2>&1 | tee experiments/logs/$name.log"
  done
done
tmux new-session -d -s shared_encode 'set -o pipefail; export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u research/experiments/shared_encode.py 2>&1 | tee experiments/logs/shared_encode.log'
for i in 60 61 62 63; do
  name=shared_audio_$i
  tmux new-session -d -s "$name" "set -o pipefail; export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u research/experiments/shared_features.py audio $i -4 2>&1 | tee experiments/logs/$name.log"
done
