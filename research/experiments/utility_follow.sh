#!/usr/bin/env bash
set -euo pipefail
while tmux has-session -t '=utility_finish' 2>/dev/null;do sleep 3;done
test -s research/results/utility_metrics.csv
bash research/experiments/utility_run.sh replay summary
for mode in diagnostic cost; do
    if [[ "$mode" == diagnostic ]];then file=discrimination;else file=cost;fi
    if [[ ! -s research/results/utility_$file.csv ]];then bash research/experiments/utility_run.sh "$mode";fi
done
