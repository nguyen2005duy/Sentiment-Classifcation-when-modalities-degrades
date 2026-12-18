#!/usr/bin/env bash
set -euo pipefail
for src in sibling severity;do
    while tmux has-session -t =asrscore_batch 2>/dev/null && ! test -e "experiments/asrscore/${src}_0000.npz";do sleep 6;done
    bash research/experiments/asrscore_finish.sh "$src"
done
while tmux has-session -t =asrscore_finish1 2>/dev/null;do sleep 5;done
test -s research/results/asrscore_fit.npz && test -s research/results/asrscore_holdout.npz
bash research/experiments/redecode_run.sh asrscore_analysis asrscore_queue
