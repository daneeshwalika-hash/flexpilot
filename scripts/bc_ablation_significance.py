"""BC-only ablation and paired significance on val_unseen61 (evaluation only, tariff v2).

Usage: uv run python scripts/bc_ablation_significance.py
Records "BC_only_e150" (Layer A) and "BC_only_layer_b_shield" (Layer B, behind EVSafetyShield) in the brain
(val + val_unseen from the same episodes) and writes results/bc_ablation_and_significance.md. There is ONE saved
bc_only model per layer (BC is deterministic given its dataset seed), so BC-only has 1 "seed"; BC+PPO has 3.
Paired differences: per-day agent - reference on the 61 val_unseen days (BC+PPO: mean over the 3 seeds per day).
"""

from __future__ import annotations

import sys

import pandas as pd

from flexpilot.agents.shield import shielded
from flexpilot.analysis.paired import PairedResult, paired_comparison
from flexpilot.baselines.ev_rules import EVSmartPVDayPlanPolicy
from flexpilot.baselines.rules import SelfConsumptionPolicy
from flexpilot.config import load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate_strategy, evaluate_with_hours, unseen_val_days

MODELS = PROJECT_ROOT / "results" / "models"
OUT = PROJECT_ROOT / "results" / "bc_ablation_and_significance.md"
SCRIPT = "scripts/bc_ablation_significance.py"
RECORD = "--no-record" not in sys.argv  # the first run recorded the BC-only strategies; re-runs must not duplicate
CASES = {
    "A": dict(cfg="household_default.yaml", folder="bc_ppo_e150", name="BC_only_e150", rule="SelfConsumption",
              bcppo="BC+PPO (150 ep)", shield=False),
    "B": dict(cfg="household_layer_b.yaml", folder="bc_ppo_layer_b", name="BC_only_layer_b_shield",
              rule="EV_SmartPV_dayplan", bcppo="BC+PPO (Layer B)+Shield", shield=True),
}


def fmt(r: PairedResult) -> str:
    sig = "yes" if r.significant else "no"
    return f"{r.mean_diff:+.3f} | [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.better} / {r.worse} / {r.equal} | {sig}"


def main() -> None:
    abl = ["| Layer | Strategy | Net cost €/day (val_unseen61) | Seeds |", "|---|---|---|---|"]
    paired = ["| Layer | Comparison (agent vs reference) | Mean diff €/day | 95 % CI | Better / worse / equal days | CI excludes 0 |",
              "|---|---|---|---|---|---|"]
    for layer, c in CASES.items():
        cfg = load_config(PROJECT_ROOT / "configs" / str(c["cfg"]))
        env = FlexHomeEnv(data=load_hourly(), split="val", config=cfg)
        unseen = [d.isoformat() for d in unseen_val_days(env)]
        folder = MODELS / str(c["folder"])
        bc_path = folder / "bc_only" / "best_model.zip"
        wrap = (lambda p, cfg=cfg: shielded(p, cfg)) if c["shield"] else (lambda p: p)  # noqa: E731
        # --- record BC-only (new strategy name, same tariff v2) and take BC+PPO from the brain-recorded models
        rec = evaluate_strategy(str(c["name"]), [wrap(bc_path)], env, 0.5, seeds=[0], script=SCRIPT,
                                config_path=PROJECT_ROOT / "configs" / ("bc_ppo_layer_b.yaml" if layer == "B" else "bc_ppo_e150.yaml"),
                                model_paths=[str(bc_path)], record=RECORD, note="BC-only ablation (saved bc_only model, no retraining)")  # fmt: skip
        bcppo_paths = [folder / f"bc_ppo_seed{s}" / "best_model.zip" for s in (0, 1, 2)]

        def per_day(policies: list[object], env: FlexHomeEnv = env, unseen: list[str] = unseen) -> pd.Series:
            runs = [evaluate_with_hours(p, env, 0.5)[0].set_index("date")["net_cost_eur"].loc[unseen] for p in policies]
            return pd.concat(runs, axis=1).mean(axis=1)  # mean over seeds per day

        bc = per_day([wrap(bc_path)])
        bcppo = per_day([wrap(p) for p in bcppo_paths])
        rule = per_day([SelfConsumptionPolicy(cfg) if layer == "A" else EVSmartPVDayPlanPolicy(cfg)])
        suffix = " + Shield" if c["shield"] else ""
        u = rec["val_unseen"]["metrics"]
        abl.append(f"| {layer} | {c['name']} (1 model) | {u['cost_eur_day_mean']:.3f} ± {u['cost_eur_day_std']:.3f} (days) | 1 |")
        from flexpilot import brain  # local: reuse the recorded BC+PPO result

        bp = next(json_r for json_r in reversed(brain.load_runs()) if json_r["strategy"] == c["bcppo"]
                  and json_r["split"] == "val_unseen" and json_r.get("tariff_version") == "netzebw_2026_v2")
        m = bp["metrics"]
        abl.append(f"| {layer} | {c['bcppo']} | {m['cost_eur_day_mean']:.3f} ± {m['cost_eur_day_std']:.3f} (seeds) | 3 |")
        for a_name, a, r_name, r in ((f"BC+PPO{suffix}", bcppo, str(c["rule"]), rule), (f"BC-only{suffix}", bc, str(c["rule"]), rule),
                                      (f"BC+PPO{suffix}", bcppo, f"BC-only{suffix}", bc)):
            paired.append(f"| {layer} | {a_name} vs {r_name} | {fmt(paired_comparison(a.to_numpy(), r.to_numpy()))} |")
        print(layer, "BC-only", float(bc.mean()), "BC+PPO", float(bcppo.mean()), "rule", float(rule.mean()), flush=True)
    text = ("# BC-only ablation and paired significance (val_unseen61, tariff netzebw_2026_v2)\n\n"
            "Evaluation only; models are the saved `best_model.zip` files. BC-only is one saved model per layer "
            "(its ± is over days); BC+PPO has 3 fine-tuning seeds (± over seeds). Layer B rows are with the EV safety shield.\n\n"
            "## BC-only vs BC+PPO\n\n" + "\n".join(abl) + "\n\n"
            "## Paired differences per day (61 days; BC+PPO = mean over its 3 seeds per day)\n\n"
            "Difference = agent - reference in €/day (negative = agent cheaper). 95 % percentile bootstrap CI of the mean over "
            "days (10,000 resamples, seed 0). Better/worse/equal: |diff| < 0.005 €/day counts as equal. Days are not independent "
            "(weather and price regimes cluster), so the CI is optimistic.\n\n" + "\n".join(paired) + "\n")
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
