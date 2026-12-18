#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1
if [[ "$1" == launch ]]; then
 for ((i=0;i<10;i++)); do
  tmux new-session -d -s replication_audio_$i "bash research/experiments/replication_run.sh audio $i"
 done
elif [[ "$1" == audio ]]; then
 nice -n 5 python -u research/experiments/replication_features.py "$2" 10 2>&1|tee experiments/logs/replication_audio_$2.log
else
 for stage in "$@"; do
  python -u research/experiments/replication_$stage.py 2>&1|tee experiments/logs/replication_$stage.log
 done
fi
