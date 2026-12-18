#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
mkdir -p experiments/logs
function severity_replay_stage() {
    local stage="$1"
    shift
    python -u "research/experiments/${stage}.py" "$@" 2>&1 |tee "experiments/logs/replay_${stage}_${1:-base}.log"
}
severity_replay_stage severity_analysis prior
severity_replay_stage severity_validate prior
severity_replay_stage severity_analysis
severity_replay_stage severity_validate
severity_replay_stage severity_paths
severity_replay_stage severity_wer
severity_replay_stage severity_links
severity_replay_stage polarity_analysis
severity_replay_stage polarity_stability
severity_replay_stage polarity_analysis transfer
