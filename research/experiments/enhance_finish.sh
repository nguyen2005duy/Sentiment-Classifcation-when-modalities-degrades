#!/usr/bin/env bash
set -euo pipefail
while tmux has-session -t '=enhance_project' 2>/dev/null;do sleep 3;done
test -s research/results/enhance_audit.csv
bash research/experiments/enhance_run.sh analysis boot check
