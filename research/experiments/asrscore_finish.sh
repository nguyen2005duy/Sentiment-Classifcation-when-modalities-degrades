#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1 TOKENIZERS_PARALLELISM=false
for src in "$@";do
    while tmux list-sessions -F '#S' | grep -E "^asrscore_${src}_[0-9]+$" >/dev/null || tmux has-session -t =asrscore_projection 2>/dev/null; do sleep 5;done
    for stage in join encode infer;do
        python -u research/experiments/asrscore_$stage.py "$src" 2>&1 |tee experiments/logs/asrscore_${stage}_$src.log
    done
    if [[ $src == utility ]];then bash research/experiments/redecode_run.sh asrscore_fit;fi
done
