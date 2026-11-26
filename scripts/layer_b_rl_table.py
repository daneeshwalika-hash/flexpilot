"""Layer B result table: rules, PPO, mode expert, BC-only, BC+PPO and LP on val91 and val_unseen61.

Usage: uv run python scripts/layer_b_rl_table.py
Gap and better/worse/equal use the BEST RULE (the cheapest rule on val_unseen61) as the reference, paired per day; all
columns after the cost columns refer to val_unseen61. Multi-seed rows: mean ± std (ddof=1) over the seeds.
Saves results/layer_b_rl.md.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from flexpilot.agents.bc import ModeExpertPolicy
from flexpilot.baselines.ev_rules import EV_RULES
from flexpilot.baselines.lp_optimum import LPOptimumPolicy
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate_with_hours, run_metrics, unseen_val_days

CONFIG = PROJECT_ROOT / "configs" / "household_layer_b.yaml"
MODELS = PROJECT_ROOT / "results" / "models"
OUT = PROJECT_ROOT / "results" / "layer_b_rl.md"
SEEDS = (0, 1, 2)


def subset(df: pd.DataFrame, dates: set[str]) -> pd.DataFrame:
    return df[df["date"].isin(dates)]


def main() -> None:
    cfg: HouseholdConfig = load_config(CONFIG)
    env = FlexHomeEnv(data=load_hourly(), split="val", config=cfg)
    unseen = {d.isoformat() for d in unseen_val_days(env)}
    cache: dict[str, list[tuple[pd.DataFrame, pd.DataFrame]]] = {}

    def run(name: str, policies: list[Any]) -> None:
        cache[name] = [evaluate_with_hours(p, env, 0.5) for p in policies]

    for name, cls in EV_RULES.items():
        run(name, [cls(cfg)])
    run("Mode expert", [ModeExpertPolicy(cfg)])
    run("LP", [LPOptimumPolicy(cfg)])
    singles = {"BC-only": MODELS / "bc_ppo_layer_b" / "bc_only" / "best_model.zip"}
    multis = {
        "PPO 500k (3 seeds)": [MODELS / "layerb_ppo" / f"layerb_ppo_seed{s}" / "best_model.zip" for s in SEEDS],
        "BC+PPO (3 seeds)": [MODELS / "bc_ppo_layer_b" / f"bc_ppo_seed{s}" / "best_model.zip" for s in SEEDS],
    }
    for name, path in singles.items():
        if path.exists():
            run(name, [path])
    for name, paths in multis.items():
        if all(p.exists() for p in paths):
            run(name, paths)

    best = min(EV_RULES, key=lambda n: float(subset(cache[n][0][0], unseen)["net_cost_eur"].mean()))
    ref_days = subset(cache[best][0][0], unseen).set_index("date")["net_cost_eur"]
    lp_mean = float(subset(cache["LP"][0][0], unseen)["net_cost_eur"].mean())

    def pm(values: list[float], fmt: str = ".3f") -> str:
        arr = np.asarray(values, dtype=float)
        return f"{arr.mean():{fmt}} ± {arr.std(ddof=1):{fmt}}" if len(arr) > 1 else f"{arr.mean():{fmt}}"

    order = ["EV_Immediate", "EV_SmartCheapest", "EV_SmartPV", "EV_SmartPV_dayplan", "PPO 500k (3 seeds)", "Mode expert",
             "BC-only", "BC+PPO (3 seeds)", "LP"]  # fmt: skip
    cols = ["Strategy", "val91 €/day", "val_unseen61 €/day", f"Opt. gap vs {best}", f"Better/worse/equal vs {best}",
            "EV from PV kWh/day", "EV in NT hours", "Battery grid-charge kWh/day", "EV shortfall kWh/day",
            "Departures below target"]  # fmt: skip
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name in order:
        if name not in cache:
            continue
        m91 = [float(d["net_cost_eur"].mean()) for d, _ in cache[name]]
        ms = [run_metrics(subset(d, unseen), subset(h, unseen), ref_days, lp_mean, cfg) for d, h in cache[name]]
        label = f"{name} (best rule)" if name == best else name
        multi = len(ms) > 1
        bwe = "/".join((f"{np.mean([m[k] for m in ms]):.1f}" if multi else f"{ms[0][k]:.0f}")
                       for k in ("days_better", "days_worse", "days_equal"))  # fmt: skip
        below = "/".join(f"{m['ev_departures_below_target']:.0f}" for m in ms)
        lines.append(
            f"| {label} | {pm(m91)} | {pm([m['net_cost_eur_day'] for m in ms])} | {pm([m['optimality_gap'] for m in ms], '.2f')} "
            f"| {bwe} | {pm([m['ev_pv_kwh_day'] for m in ms], '.2f')} | {pm([100 * m['ev_nt_share'] for m in ms], '.0f')} % "
            f"| {pm([m['grid_charge_kwh_day'] for m in ms], '.2f')} | {pm([m['ev_shortfall_kwh_day'] for m in ms], '.2f')} "
            f"| {below} of {ms[0]['ev_departures']:.0f} |"
        )
    note = (f"Layer B (battery + EV), consistent EV start, battery SoC 0.5. Net cost €/day = bill + wear + EV shortfall penalty - "
            f"terminal values. Best rule = {best} (cheapest rule on val_unseen61). Gap = (strategy - LP) / ({best} - LP), better/worse/"
            f"equal = paired days vs {best}. All columns after val_unseen61 refer to val_unseen61 (61 days). ± = std over the 3 seeds "
            f"(multi-seed rows only); single policies are shown without ±. 'Departures below target' of the 3 seeds as a/b/c.")
    text = "# Layer B: rules vs RL\n\n" + "\n".join(lines) + "\n\n" + note + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
