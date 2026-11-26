"""Backfill the project brain: re-evaluate all existing agents on val (91 days) and val_unseen (61 days).

Usage: uv run python scripts/backfill_brain.py
Sequential; appends one record per strategy and split to brain/runs.jsonl and compares the val91 mean
with the reference numbers below (differences > 0.005 €/day are reported).
"""

from __future__ import annotations

from flexpilot.agents.bc import ModeExpertPolicy
from flexpilot.agents.q_learning import QLearningAgent
from flexpilot.baselines.lp_optimum import LPOptimumPolicy
from flexpilot.baselines.rules import IdlePolicy, PriceThresholdPolicy, SelfConsumptionPolicy
from flexpilot.config import load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate_strategy

MODELS = PROJECT_ROOT / "results" / "models"
BC_CFG = PROJECT_ROOT / "configs" / "bc_ppo.yaml"
SCRIPT = "scripts/backfill_brain.py"
# Reference val91 numbers (€/day) given for the check.
REFERENCE = {"Idle (no battery)": 1.567, "SelfConsumption": 0.454, "PriceThreshold": 1.188, "Q-learning (tabular)": 0.704,
             "PPO 500k ent_coef=0": 0.450, "PPO 500k ent_coef=0.01": 0.449, "Mode expert (LP -> modes)": 0.320,
             "BC-only (30 ep)": 0.405, "BC+PPO (30 ep)": 0.377, "LP optimum": 0.277}  # fmt: skip


def main() -> None:
    cfg = load_config()
    env = FlexHomeEnv(data=load_hourly(), split="val", config=cfg)
    ppo = lambda ent: [MODELS / f"ppo_ent{ent}_seed{s}" / "best_model.zip" for s in (42, 43, 44)]  # noqa: E731
    jobs = [
        ("Idle (no battery)", [IdlePolicy(cfg)], [None], None, None),
        ("SelfConsumption", [SelfConsumptionPolicy(cfg)], [None], None, None),
        ("PriceThreshold", [PriceThresholdPolicy(cfg)], [None], None, None),
        ("Q-learning (tabular)", [QLearningAgent().load(MODELS / f"q_table_seed{s}.npy") for s in (42, 43, 44)],
         [42, 43, 44], [str(MODELS / f"q_table_seed{s}.npy") for s in (42, 43, 44)], None),
        ("PPO 500k ent_coef=0", ppo(0.0), [42, 43, 44], [str(p) for p in ppo(0.0)], None),
        ("PPO 500k ent_coef=0.01", ppo(0.01), [42, 43, 44], [str(p) for p in ppo(0.01)], None),
        ("Mode expert (LP -> modes)", [ModeExpertPolicy(cfg)], [None], None, BC_CFG),
        ("BC-only (30 ep)", [MODELS / "bc_ppo" / "bc_only" / "best_model.zip"], [0],
         [str(MODELS / "bc_ppo" / "bc_only" / "best_model.zip")], BC_CFG),
        ("BC+PPO (30 ep)", [MODELS / "bc_ppo" / f"bc_ppo_seed{s}" / "best_model.zip" for s in (0, 1, 2)], [0, 1, 2],
         [str(MODELS / "bc_ppo" / f"bc_ppo_seed{s}" / "best_model.zip") for s in (0, 1, 2)], BC_CFG),
        ("LP optimum", [LPOptimumPolicy(cfg)], [None], None, None),
    ]
    for name, policies, seeds, paths, config_path in jobs:
        res = evaluate_strategy(name, policies, env, 0.5, seeds=seeds, script=SCRIPT, config_path=config_path,
                                model_paths=paths, note="backfill")  # fmt: skip
        v, u = res["val"]["metrics"], res["val_unseen"]["metrics"]
        diff = v["cost_eur_day_mean"] - REFERENCE[name]
        flag = "  <-- DIFF > 0.005" if abs(diff) > 0.005 else ""
        print(f"{name:<28} val91 {v['cost_eur_day_mean']:.3f} ± {v['cost_eur_day_std']:.3f} "
              f"(ref {REFERENCE[name]:.3f}, {diff:+.4f}){flag} | unseen61 {u['cost_eur_day_mean']:.3f} ± "
              f"{u['cost_eur_day_std']:.3f}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
