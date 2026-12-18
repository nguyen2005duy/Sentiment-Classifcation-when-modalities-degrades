#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ "$1" == launch ]]; then
    mkdir -p experiments/holdout_speech experiments/logs
    for pair in data:6 encode:6 audio:4; do
        mode=${pair%:*};n=${pair#*:}
        for ((i=0;i<n;i++));do tmux new-session -d -s holdout_${mode}_$i "bash research/experiments/holdout_run.sh $mode $i $n";done
    done
elif [[ "$1" == encode || "$1" == data || "$1" == assist || "$1" == audio ]]; then
    python -u research/experiments/holdout_$1.py "$2" "$3" 2>&1|tee experiments/logs/holdout_$1_$2.log
else
    for stage in "$@";do
        python -u research/experiments/holdout_$stage.py 2>&1|tee experiments/logs/holdout_$stage.log
    done
fi
