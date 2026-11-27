#!/usr/bin/env bash
# Tariff v2 re-run, stages 2-4, strictly sequential. A failed step is logged and the pipeline continues (a closed Layer B
# BC branch skips BC+PPO and the BC rows of the shield table). Logs: logs/v2_s<stage>_<name>.log, summary: logs/v2_rest.log.
# Usage: nohup bash scripts/run_v2_rest.sh > logs/v2_rest.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export MLFLOW_DISABLE_AGENT_HINT=1
run() { local tag=$1 name=$2; shift 2; local t0=$SECONDS; uv run python "$@" > "logs/v2_s${tag}_${name}.log" 2>&1; local rc=$?; echo "$(date +%H:%M:%S) s${tag} ${name} exit ${rc} after $((SECONDS - t0)) s"; return $rc; }
A=configs/bc_ppo_e150.yaml; B=configs/bc_ppo_layer_b.yaml
# --- Stage 2: BC + PPO fine-tuning
run 2 a_expert scripts/train_bc_ppo.py --config $A --stage expert
run 2 a_bc scripts/train_bc_ppo.py --config $A --stage bc && run 2 a_finetune scripts/train_bc_ppo.py --config $A --stage finetune
BC_B=no
run 2 b_expert scripts/train_bc_ppo.py --config $B --stage expert
if run 2 b_bc scripts/train_bc_ppo.py --config $B --stage bc; then run 2 b_finetune scripts/train_bc_ppo.py --config $B --stage finetune && BC_B=yes; fi
echo "Layer B BC branch: $BC_B"
# --- Stage 3: plain PPO (Layer A seeds 42-44 as in v1, Layer B seeds 0-2), then the shield table
for s in 42 43 44; do run 3 a_ppo_seed$s scripts/train_ppo.py --seed $s --total-timesteps 500000 --ent-coef 0.0; done
run 3 a_ppo_eval scripts/compare_ppo_ent_coef.py --ent-coefs 0.0 --seeds 42 43 44
run 3 b_ppo scripts/train_bc_ppo.py --config $B --stage plain_ppo
# --- Stage 4: DQN
for layer in A B; do
  l=$(echo "$layer" | tr 'AB' 'ab')
  for seed in 0 1 2; do run 4 ${l}_dqn_seed$seed scripts/train_dqn.py --layer $layer --stage train --seed $seed; done
  run 4 ${l}_dqn_eval scripts/train_dqn.py --layer $layer --stage eval
done
# --- Layer B shield table (PPO with/without shield, expert, BC if the branch is open)
if [ "$BC_B" = yes ]; then run 5 b_shield scripts/layer_b_shield.py --no-dqn; else run 5 b_shield scripts/layer_b_shield.py --no-dqn --no-bc; fi
echo "ALL DONE"
