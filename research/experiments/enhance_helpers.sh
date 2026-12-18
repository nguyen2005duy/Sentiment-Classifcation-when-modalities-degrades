#!/usr/bin/env bash
set -euo pipefail
for i in {0..4};do
    while tmux has-session -t "=enhance_data_$i" 2>/dev/null;do sleep 5;done
    tmux new-session -d -s enhance_assist_$i "bash research/experiments/enhance_run.sh assist $i 5"
done
