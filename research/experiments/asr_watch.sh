#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
until [[ -f research/results/asr_Softmax_nearest.npz && -f research/results/asr_TMC_nearest.npz ]]; do
    if ! tmux has-session -t '=asr_train_Softmax' 2>/dev/null && ! tmux has-session -t '=asr_train_TMC' 2>/dev/null; then
        echo 'Training ended before all predictions were written'
        exit 1
    fi
    sleep 5
done
python research/experiments/analyze_asr.py && python research/experiments/check_asr.py && python research/experiments/plot_asr.py
