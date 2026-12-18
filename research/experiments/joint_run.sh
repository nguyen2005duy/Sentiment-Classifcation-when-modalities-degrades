#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ "$1" == launch ]]; then
  for pair in decode:4 encode:5 clean:6; do
    mode=${pair%:*};n=${pair#*:}
    for ((i=0;i<n;i++)); do
      tmux new-session -d -s joint_speech_${mode}_$i "bash research/experiments/joint_run.sh $mode $i $n"
    done
  done
elif [[ "$1" == encode || "$1" == decode || "$1" == clean ]]; then
  python -u research/experiments/joint_$1.py "$2" "$3" 2>&1|tee experiments/logs/joint_speech_$1_$2.log
else
  for stage in "$@"; do
    python -u research/experiments/joint_$stage.py 2>&1|tee experiments/logs/joint_speech_$stage.log
  done
fi
