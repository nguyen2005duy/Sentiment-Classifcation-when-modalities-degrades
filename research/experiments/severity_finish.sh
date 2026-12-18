#!/usr/bin/env bash
set -euo pipefail
while tmux has-session -t =severity_project 2>/dev/null;do sleep 10;done
test -s research/results/veto_severity.npz && test -s research/results/severity_prior_summary.csv || exit 1
bash research/experiments/severity_run.sh features analysis validate
