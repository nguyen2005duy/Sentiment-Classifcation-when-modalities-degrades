#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ "$1" == launch ]]; then
    mkdir -p experiments/severity_speech experiments/logs
    for pair in data:6 encode:4 audio:7; do
        mode=${pair%:*};n=${pair#*:}
        for ((i=0;i<n;i++));do tmux new-session -d -s severity_${mode}_$i "bash research/experiments/severity_run.sh $mode $i $n";done
    done
elif [[ "$1" == encode || "$1" == data || "$1" == assist || "$1" == audio ]]; then
    python -u research/experiments/severity_$1.py "$2" "$3" 2>&1|tee experiments/logs/severity_$1_$2.log
else
    for stage in "$@";do
        python -u research/experiments/severity_$stage.py 2>&1|tee experiments/logs/severity_$stage.log
    done
fi
