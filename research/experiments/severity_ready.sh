#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u research/experiments/severity_features.py sibling beam holdout lock 2>&1 |tee experiments/logs/severity_prior_features.log
python -u research/experiments/severity_analysis.py prior 2>&1 |tee experiments/logs/severity_prior_analysis.log
python -u research/experiments/severity_validate.py prior 2>&1 |tee experiments/logs/severity_prior_validate.log
