#!/usr/bin/env bash
set -eu
for j in {0..5}; do
    while tmux has-session -t =holdout_data_$j 2>/dev/null;do sleep 4;done
    tmux new-session -d -s holdout_assist_$j "bash research/experiments/holdout_run.sh assist $j 10"
done
for j in {0..3}; do
    while tmux has-session -t =holdout_encode_$j 2>/dev/null;do sleep 4;done
    tmux new-session -d -s holdout_assist_$((j+6)) "bash research/experiments/holdout_run.sh assist $((j+6)) 10"
done
