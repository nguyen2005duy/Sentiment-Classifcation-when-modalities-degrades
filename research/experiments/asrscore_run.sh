#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ $1 == launch ]];then
    for ((i=0;i<$3;i++));do tmux new-session -d -s asrscore_$2_$i "bash research/experiments/asrscore_run.sh $2 $i $3";done
else
    python -u research/experiments/asrscore_extract.py "$@" 2>&1|tee experiments/logs/asrscore_$1_$2.log
fi
