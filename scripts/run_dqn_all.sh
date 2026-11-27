#!/usr/bin/env bash
# Sequential DQN pipeline: Layer A seeds 0,1,2 -> Layer B seeds 0,1,2 -> evaluation of both layers.
# Usage: nohup bash scripts/run_dqn_all.sh > logs/dqn_all.log 2>&1 &
# Per-run logs: logs/dqn_<layer>_s<seed>.log (layer a|b), evaluation logs: logs/dqn_<layer>_eval.log.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export MLFLOW_DISABLE_AGENT_HINT=1
for layer in A B; do
  l=$(echo "$layer" | tr 'AB' 'ab')
  for seed in 0 1 2; do
    uv run python scripts/train_dqn.py --layer "$layer" --stage train --seed "$seed" > "logs/dqn_${l}_s${seed}.log" 2>&1
  done
  uv run python scripts/train_dqn.py --layer "$layer" --stage eval > "logs/dqn_${l}_eval.log" 2>&1
done
echo "ALL DONE"
