#!/usr/bin/env bash
# Layer B part of the sequential DQN pipeline (seeds 0,1,2, then evaluation). Same logs as scripts/run_dqn_all.sh.
# Usage: nohup bash scripts/run_dqn_b.sh > logs/dqn_b_all.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export MLFLOW_DISABLE_AGENT_HINT=1
for seed in 0 1 2; do
  uv run python scripts/train_dqn.py --layer B --stage train --seed "$seed" > "logs/dqn_b_s${seed}.log" 2>&1
done
uv run python scripts/train_dqn.py --layer B --stage eval > logs/dqn_b_eval.log 2>&1
echo "ALL DONE"
