#!/usr/bin/env bash
set -euo pipefail
while tmux has-session -t '=utility_project' 2>/dev/null;do sleep 5;done
test -s experiments/utility_speech/grad_utility.npz
bash research/experiments/utility_run.sh fit analysis boot check diagnostic cost
