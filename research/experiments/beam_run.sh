#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ "$1" == launch ]]; then
    mkdir -p experiments/beam_speech experiments/logs
    for pair in decode:6 encode:7; do
        mode=${pair%:*};n=${pair#*:}
        for ((i=0;i<n;i++));do tmux new-session -d -s beam_${mode}_$i "bash research/experiments/beam_run.sh $mode $i $n";done
    done
elif [[ "$1" == timing ]]; then
    python -u research/experiments/beam_timing.py "$2" 2>&1|tee experiments/logs/beam_timing_$2.log
elif [[ "$1" == encode || "$1" == decode ]]; then
    python -u research/experiments/beam_$1.py "$2" "$3" 2>&1|tee experiments/logs/beam_$1_$2.log
else
    for stage in "$@";do
        python -u research/experiments/beam_$stage.py 2>&1|tee experiments/logs/beam_$stage.log
    done
fi
