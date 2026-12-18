#!/usr/bin/env bash
set -euo pipefail
while tmux has-session -t =severity_project 2>/dev/null; do sleep 12;done
test -s research/results/veto_severity.npz
bash research/experiments/severity_run.sh cross paths
