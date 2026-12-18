#!/usr/bin/env bash
set -eu
for i in 652 653 654 655; do
    tmux new-session -d -s mosi_vision_$i "bash research/experiments/mosi_run.sh vision $i -4"
done
