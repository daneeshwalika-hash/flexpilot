#!/usr/bin/env bash
# Tariff v2 re-run, stage 1: rules, LP, LP_no_batt_grid (headroom), mode expert + gate, both layers. Sequential.
# Usage: nohup bash scripts/run_v2_stage1.sh > logs/v2_stage1.log 2>&1 &    (logs: logs/v2_s1_*.log)
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export MLFLOW_DISABLE_AGENT_HINT=1
run() { local name=$1; shift; local t0=$SECONDS; uv run python "$@" > "logs/v2_s1_${name}.log" 2>&1; echo "$name exit $? after $((SECONDS - t0)) s"; }
# --q-seeds 9999 / missing PPO path: tabular Q-learning is closed and the old PPO model is not re-recorded here.
run a_baselines scripts/evaluate_baselines.py --split val --q-seeds 9999 --ppo-model /nonexistent/best_model.zip
run a_gate scripts/train_bc_ppo.py --config configs/bc_ppo_e150.yaml --stage expert
run b_baselines scripts/evaluate_layer_b.py
run b_gate scripts/train_bc_ppo.py --config configs/bc_ppo_layer_b.yaml --stage expert
echo "ALL DONE"
