#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while tmux has-session -t =severity_project 2>/dev/null;do sleep 10;done
test -s research/results/veto_severity.npz
python -u research/experiments/polarity_inputs.py severity 2>&1 |tee experiments/logs/polarity_transfer_inputs.log
python -u research/experiments/polarity_analysis.py transfer 2>&1 |tee experiments/logs/polarity_transfer.log
