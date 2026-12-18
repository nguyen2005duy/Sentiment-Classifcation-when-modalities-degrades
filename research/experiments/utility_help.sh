#!/usr/bin/env bash
set -euo pipefail
for i in {0..3};do
    while tmux has-session -t "=utility_data_$i" 2>/dev/null;do sleep 3;done
    tmux new-session -d -s utility_assist_$i "bash research/experiments/utility_run.sh assist $i 4"
done
