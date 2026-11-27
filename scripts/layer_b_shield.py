"""Cost of safety: Layer B policies with and without the EV safety shield (val91 + val_unseen61).

Usage: uv run python scripts/layer_b_shield.py [--no-bc] [--no-dqn]
--no-bc: leave out BC-only / BC+PPO (the BC branch was closed because the gate failed; stale models must not be evaluated).
DQN (3 seeds, results/models/dqn_layer_b) is included unless --no-dqn.
No retraining: the shield wraps the trained policies at evaluation time. Every shielded variant is recorded in the brain
via ``evaluate_strategy`` (name suffix "+Shield", layer B). Gap and better/worse/equal use the best rule
(cheapest rule on val_unseen61) as reference, paired per day; all columns after the cost columns are val_unseen61.
Cost of safety = shielded - unshielded mean net cost (positive = the shield costs money). Saves results/layer_b_shield.md.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd

from flexpilot.agents.bc import ModeExpertPolicy
from flexpilot.agents.dqn import DQNPolicy
from flexpilot.agents.shield import shielded
from flexpilot.baselines.ev_rules import EV_RULES
from flexpilot.baselines.lp_optimum import LPOptimumPolicy
from flexpilot.config import load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate_strategy, evaluate_with_hours, run_metrics, unseen_val_days

CONFIG = PROJECT_ROOT / "configs" / "household_layer_b.yaml"
MODELS = PROJECT_ROOT / "results" / "models"
OUT = PROJECT_ROOT / "results" / "layer_b_shield.md"
SCRIPT = "scripts/layer_b_shield.py"
SEEDS = (0, 1, 2)
Result = list[tuple[pd.DataFrame, pd.DataFrame]]


def pm(values: list[float], fmt: str = ".3f") -> str:
    arr = np.asarray(values, dtype=float)
    return f"{arr.mean():{fmt}} ± {arr.std(ddof=1):{fmt}}" if len(arr) > 1 else f"{arr.mean():{fmt}}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-bc", action="store_true")
    parser.add_argument("--no-dqn", action="store_true")
    args = parser.parse_args()
    cfg = load_config(CONFIG)
    env = FlexHomeEnv(data=load_hourly(), split="val", config=cfg)
    unseen = {d.isoformat() for d in unseen_val_days(env)}

    def sub(df: pd.DataFrame) -> pd.DataFrame:
        return df[df["date"].isin(unseen)]

    def run(policies: list[Any]) -> Result:
        return [evaluate_with_hours(p, env, 0.5) for p in policies]

    agents: dict[str, tuple[list[Any], list[int | None]]] = {
        "PPO 500k (Layer B)": ([MODELS / "layerb_ppo" / f"layerb_ppo_seed{s}" / "best_model.zip" for s in SEEDS], list(SEEDS)),
        "Mode expert (LP -> modes)": ([ModeExpertPolicy(cfg)], [None]),
        "BC-only (Layer B)": ([MODELS / "bc_ppo_layer_b" / "bc_only" / "best_model.zip"], [0]),
        "BC+PPO (Layer B)": ([MODELS / "bc_ppo_layer_b" / f"bc_ppo_seed{s}" / "best_model.zip" for s in SEEDS], list(SEEDS)),
        "DQN 500k (Layer B)": ([DQNPolicy(MODELS / "dqn_layer_b" / f"dqn_layer_b_seed{s}" / "best_model.zip") for s in SEEDS], list(SEEDS)),
    }
    if args.no_bc:
        agents = {k: v for k, v in agents.items() if not k.startswith("BC")}
    if args.no_dqn:
        agents = {k: v for k, v in agents.items() if not k.startswith("DQN")}
    results: dict[str, Result] = {}
    for name, (policies, seeds) in agents.items():
        results[name] = run(policies)
        results[f"{name}+Shield"] = run([shielded(p, cfg) for p in policies])
        paths = [str(p) for p in policies if not hasattr(p, "act")]
        evaluate_strategy(f"{name}+Shield", [shielded(p, cfg) for p in policies], env, 0.5, seeds=seeds, script=SCRIPT,
                          config_path=CONFIG, model_paths=paths or None, note="EV safety shield, no retraining")  # fmt: skip
    for name, cls in EV_RULES.items():
        results[name] = run([cls(cfg)])
    results["LP"] = run([LPOptimumPolicy(cfg)])

    best = min(EV_RULES, key=lambda n: float(sub(results[n][0][0])["net_cost_eur"].mean()))
    ref = sub(results[best][0][0]).set_index("date")["net_cost_eur"]
    lp_mean = float(sub(results["LP"][0][0])["net_cost_eur"].mean())

    cols = ["Strategy", "val91 €/day", "val_unseen61 €/day", f"Opt. gap vs {best}", f"Better/worse/equal vs {best}",
            "Departures below target", "EV shortfall kWh/day", "Shield overrides/day",
            "Cost of safety €/day (val91 / val_unseen61)"]  # fmt: skip
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    order = [best, "PPO 500k (Layer B)", "PPO 500k (Layer B)+Shield", "DQN 500k (Layer B)", "DQN 500k (Layer B)+Shield",
             "Mode expert (LP -> modes)", "Mode expert (LP -> modes)+Shield", "BC-only (Layer B)", "BC-only (Layer B)+Shield",
             "BC+PPO (Layer B)", "BC+PPO (Layer B)+Shield", "LP"]  # fmt: skip
    for name in (n for n in order if n in results or n == best):
        runs = results[name]
        ms = [run_metrics(sub(d), sub(h), ref, lp_mean, cfg) for d, h in runs]
        multi = len(ms) > 1
        bwe = "/".join((f"{np.mean([m[k] for m in ms]):.1f}" if multi else f"{ms[0][k]:.0f}")
                       for k in ("days_better", "days_worse", "days_equal"))  # fmt: skip
        below = "/".join(f"{m['ev_departures_below_target']:.0f}" for m in ms) + f" of {ms[0]['ev_departures']:.0f}"
        cost91 = [float(d["net_cost_eur"].mean()) for d, _ in runs]
        safety = ""
        if name.endswith("+Shield"):
            plain = results[name.removesuffix("+Shield")]
            c91 = np.mean(cost91) - np.mean([float(d["net_cost_eur"].mean()) for d, _ in plain])
            cu = np.mean([m["net_cost_eur_day"] for m in ms]) - np.mean([float(sub(d)["net_cost_eur"].mean()) for d, _ in plain])
            safety = f"{c91:+.3f} / {cu:+.3f}"
        label = f"{name} (best rule)" if name == best else name
        lines.append(
            f"| {label} | {pm(cost91)} | {pm([m['net_cost_eur_day'] for m in ms])} | {pm([m['optimality_gap'] for m in ms], '.2f')} "
            f"| {bwe} | {below} | {pm([m['ev_shortfall_kwh_day'] for m in ms], '.2f')} "
            f"| {pm([m['ev_shield_overrides_day'] for m in ms], '.2f')} | {safety} |"
        )
    note = ("Layer B, val split, battery SoC 0.5, EV start = nominal. Net cost = bill + wear + EV shortfall penalty - terminal values. "
            f"Shield: forces EV FAST when the target would no longer be reachable (margin {cfg.ev.shield_margin_kwh} kWh), battery action "
            f"unchanged, no retraining. Columns after val_unseen61 are val_unseen61 (61 days); 'Departures below target' per seed as "
            f"a/b/c. ± = std over the 3 seeds (multi-seed rows only). Best rule = {best}.")  # fmt: skip
    text = "# Layer B: cost of the EV safety shield\n\n" + "\n".join(lines) + "\n\n" + note + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
