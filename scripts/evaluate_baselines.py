"""Evaluate the rule baselines and the LP optimum on every day of a split.

Usage:
    uv run python scripts/evaluate_baselines.py --split val

Prints a summary table, saves it to results/tables/baselines_<split>.csv (per-day rows in
baselines_<split>_days.csv) and plots the LP schedule of the split's day with the largest
day-ahead price spread.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import pandas as pd

from flexpilot.app_support import largest_spread_day
from flexpilot.baselines.lp_optimum import LPOptimumPolicy, solve_env_day
from flexpilot.baselines.rules import IdlePolicy, PriceThresholdPolicy, SelfConsumptionPolicy
from flexpilot.config import load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate
from flexpilot.eval.plots import plot_episode

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
REFERENCE = "Idle (no battery)"
LP_NAME = "LP optimum (upper bound)"


def summarise(per_day: pd.DataFrame) -> pd.DataFrame:
    """Mean/std per strategy and savings vs the Idle reference (per day, on the net cost)."""
    ref = per_day[per_day["strategy"] == REFERENCE].set_index("date")["net_cost_eur"]
    rows = []
    for name, g in per_day.groupby("strategy", sort=False):
        saved = ref.loc[g["date"]].to_numpy() - g["net_cost_eur"].to_numpy()
        rows.append(
            {
                "strategy": name,
                "days": len(g),
                "bill_eur_day": g["cost_eur"].mean(),
                "net_cost_eur_day": g["net_cost_eur"].mean(),
                "net_cost_std": g["net_cost_eur"].std(),
                "savings_eur_day": saved.mean(),
                "savings_pct": 100 * saved.sum() / ref.loc[g["date"]].abs().sum(),
                "cycles_day": g["equivalent_full_cycles"].mean(),
                "import_kwh_day": g["import_kwh"].mean(),
                "share_import_negative_price": g["share_import_negative_price"].mean(),
            }
        )
    return pd.DataFrame(rows)


def format_table(summary: pd.DataFrame) -> str:
    out = pd.DataFrame(
        {
            "Strategy": summary["strategy"],
            "Days": summary["days"],
            "Bill €/day": summary["bill_eur_day"].map("{:.2f}".format),
            "Net cost €/day (± std)": [
                f"{m:.2f} ± {s:.2f}" for m, s in zip(summary["net_cost_eur_day"], summary["net_cost_std"], strict=True)
            ],
            "Savings vs Idle €/day": summary["savings_eur_day"].map("{:+.2f}".format),
            "Savings %": summary["savings_pct"].map("{:+.1f} %".format),
            "Cycles/day": summary["cycles_day"].map("{:.2f}".format),
        }
    )
    return out.to_string(index=False)


def print_sanity_checks(per_day: pd.DataFrame, env: FlexHomeEnv, roundtrip: float, start_soc: float) -> None:
    """Checks that the reward design is not exploited (see README, MDP section)."""
    print("\nSanity checks")
    lp = per_day[per_day["strategy"] == LP_NAME]
    print(f"  LP mean end SoC: {lp['end_soc'].mean():.2f} (every day starts at {start_soc:.2f})")
    print(f"  Days the LP grid-charges in the last hour (23:00): {(lp['grid_charge_last_hour_kwh'] > 1e-6).sum()}"
          f" of {len(lp)} (total {lp['grid_charge_last_hour_kwh'].sum():.2f} kWh)")  # fmt: skip
    print("  Battery energy exported to the grid (kWh, all days, must be 0):")
    for name, g in per_day.groupby("strategy", sort=False):
        print(f"    {name:<26} {g['battery_export_kwh'].sum():.4f}")
    # Discharging at 23:00 can only pay off if that hour costs more than p_mean / roundtrip.
    expensive_23 = 0
    for day in env.days:
        env.reset(seed=0, options={"date": day.isoformat(), "soc": 0.5})
        buy = env.day_inputs()["buy_price"].to_numpy()
        expensive_23 += int(buy[-1] > buy.mean() / roundtrip)
    print(
        f"  Days where 23:00 buy price > p_mean / roundtrip (late discharge could pay): {expensive_23} of {len(env.days)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--n-days", type=int, default=None, help="only the first N days (default: all)")
    parser.add_argument("--start-soc", type=float, default=0.5)
    args = parser.parse_args()

    cfg = load_config()
    df = load_hourly()
    env = FlexHomeEnv(data=df, split=args.split, config=cfg)
    strategies: dict[str, Any] = {
        REFERENCE: IdlePolicy(cfg),
        "SelfConsumption": SelfConsumptionPolicy(cfg),
        "PriceThreshold": PriceThresholdPolicy(cfg),
        LP_NAME: LPOptimumPolicy(cfg),
    }
    frames = []
    for name, policy in strategies.items():
        t0 = time.perf_counter()
        res = evaluate(policy, args.split, args.n_days, args.start_soc, env=env)
        frames.append(res.assign(strategy=name))
        print(f"{name:<26} {len(res)} days in {time.perf_counter() - t0:.1f} s")
    per_day = pd.concat(frames, ignore_index=True)
    summary = summarise(per_day)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLE_DIR / f"baselines_{args.split}.csv", index=False, float_format="%.4f")
    per_day.to_csv(TABLE_DIR / f"baselines_{args.split}_days.csv", index=False, float_format="%.4f")
    print()
    print(
        f"Split {args.split}, start SoC {args.start_soc:.2f}. Net cost = bill + wear − value of stored-energy change."
    )
    print(format_table(summary))

    print_sanity_checks(per_day, env, cfg.battery.efficiency_roundtrip, args.start_soc)

    best = largest_spread_day(df, env.days)
    env.reset(seed=0, options={"date": best.isoformat(), "soc": args.start_soc})
    lp = solve_env_day(env)
    title = f"LP optimum (perfect foresight) - {best:%a %d %b %Y} ({args.split} split)"
    path = plot_episode(lp.schedule, title, Path(FIG_DIR) / f"episode_lp_{best.isoformat()}.png")
    print(f"\nLP on {best}: bill {lp.cost_eur:.2f} €, net cost {lp.objective_eur:.2f} € ({lp.status}); saved {path}")
    print(f"Saved {TABLE_DIR / f'baselines_{args.split}.csv'}")


if __name__ == "__main__":
    main()
