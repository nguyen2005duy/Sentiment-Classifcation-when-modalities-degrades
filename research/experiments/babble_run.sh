#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1
if [[ "$1" == launch ]]; then
 for pair in audio:8 decode:2; do
    mode=${pair%:*}; n=${pair#*:}
    for ((i=0;i<n;i++)); do
        tmux new-session -d -s "babble_${mode}_$i" "bash research/experiments/babble_run.sh $mode $i $n"
    done
 done
elif [[ $# == 3 ]]; then
  python -u research/experiments/babble_features.py "$@" 2>&1 | tee experiments/logs/babble_$1_$2.log
else
  python -u research/experiments/babble_$1.py 2>&1 | tee experiments/logs/babble_$1.log
fi
