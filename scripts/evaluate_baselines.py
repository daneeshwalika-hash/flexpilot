"""Evaluate the rule baselines and the LP optimum on every day of a split.

Usage:
    uv run python scripts/evaluate_baselines.py --split val
    uv run python scripts/evaluate_baselines.py --split val --q-seeds 42 43 44
    uv run python scripts/evaluate_baselines.py --split val --ppo-model results/models/ppo_seed42/best_model.zip

The Q-learning agent (results/models/q_table_seed<seed>.npy, seed 42 by default) is played
greedily; with several --q-seeds its per-day metrics are averaged over the seeds. PPO
(--ppo-model, default results/models/ppo_seed42/best_model.zip) is played deterministically; it
is labelled with the training steps from the train_info.json next to the model.

Prints a summary table, saves it to results/tables/baselines_<split>.csv (per-day rows in
baselines_<split>_days.csv) and plots the LP schedule of the split's day with the largest
day-ahead price spread.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from flexpilot.agents.q_learning import QLearningAgent
from flexpilot.app_support import largest_spread_day
from flexpilot.baselines.lp_optimum import LPOptimumPolicy, solve_env_day
from flexpilot.baselines.rules import IdlePolicy, PriceThresholdPolicy, SelfConsumptionPolicy
from flexpilot.config import load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import Split, load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate, evaluate_strategy
from flexpilot.eval.plots import plot_episode

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
MODEL_DIR = PROJECT_ROOT / "results" / "models"
REFERENCE = "Idle (no battery)"
SELF_CONSUMPTION = "SelfConsumption"
LP_NAME = "LP optimum (upper bound)"
EQUAL_TOL_EUR = 1e-6  # per-day differences up to this count as "equal"


def summarise(per_day: pd.DataFrame) -> pd.DataFrame:
    """Per strategy: net cost, savings vs Idle, cycles, optimality gap and paired difference vs SelfConsumption.

    Optimality gap = (strategy - LP) / (SelfConsumption - LP) on the mean net cost: 0 = LP optimum,
    1 = as good as SelfConsumption, > 1 = worse. Paired difference = strategy - SelfConsumption per
    day (negative = cheaper); better / worse / equal count the days by the sign of that difference.
    """
    by = {name: g.set_index("date") for name, g in per_day.groupby("strategy", sort=False)}
    ref = by[REFERENCE]["net_cost_eur"]
    sc = by[SELF_CONSUMPTION]["net_cost_eur"]
    lp_mean = by[LP_NAME]["net_cost_eur"].mean() if LP_NAME in by else float("nan")
    rows = []
    for name, g in by.items():
        cost = g["net_cost_eur"]
        saved = ref.loc[g.index] - cost
        diff = cost - sc.loc[g.index]
        rows.append(
            {
                "strategy": name,
                "days": len(g),
                "bill_eur_day": g["cost_eur"].mean(),
                "net_cost_eur_day": cost.mean(),
                "net_cost_std": cost.std(),
                "savings_eur_day": saved.mean(),
                "savings_pct": 100 * saved.sum() / ref.loc[g.index].abs().sum(),
                "cycles_day": g["equivalent_full_cycles"].mean(),
                "import_kwh_day": g["import_kwh"].mean(),
                "share_import_negative_price": g["share_import_negative_price"].mean(),
                "optimality_gap": (cost.mean() - lp_mean) / (sc.mean() - lp_mean),
                "diff_vs_sc_mean": diff.mean(),
                "diff_vs_sc_std": diff.std(),
                "days_better_than_sc": int((diff < -EQUAL_TOL_EUR).sum()),
                "days_worse_than_sc": int((diff > EQUAL_TOL_EUR).sum()),
                "days_equal_to_sc": int((diff.abs() <= EQUAL_TOL_EUR).sum()),
            }
        )
    return pd.DataFrame(rows)


def format_table(summary: pd.DataFrame) -> str:
    s = summary
    out = pd.DataFrame(
        {
            "Strategy": s["strategy"],
            "Days": s["days"],
            "Net cost €/day (± std)": [
                f"{m:.3f} ± {d:.3f}" for m, d in zip(s["net_cost_eur_day"], s["net_cost_std"], strict=True)
            ],
            "Saved vs Idle €/day": s["savings_eur_day"].map("{:+.3f}".format),
            "Saved %": s["savings_pct"].map("{:+.1f} %".format),
            "Cycles/day": s["cycles_day"].map("{:.2f}".format),
            "Opt. gap": s["optimality_gap"].map("{:.2f}".format),
            "Δ vs SC €/day (± std)": [
                f"{m:+.3f} ± {d:.3f}" for m, d in zip(s["diff_vs_sc_mean"], s["diff_vs_sc_std"], strict=True)
            ],
            "Better/worse/equal vs SC": [
                f"{b}/{w}/{e}"
                for b, w, e in zip(
                    s["days_better_than_sc"], s["days_worse_than_sc"], s["days_equal_to_sc"], strict=True
                )
            ],
        }
    )
    return out.to_string(index=False)


def evaluate_q_learning(
    seeds: list[int], split: Split, n_days: int | None, start_soc: float, env: FlexHomeEnv
) -> tuple[str, pd.DataFrame] | None:
    """Greedy Q-table(s); per-day metrics averaged over the seeds. None if no table exists."""
    used = [s for s in seeds if (MODEL_DIR / f"q_table_seed{s}.npy").exists()]
    for s in sorted(set(seeds) - set(used)):
        print(f"WARNING: {MODEL_DIR / f'q_table_seed{s}.npy'} missing (run scripts/train_q_learning.py)")
    if not used:
        return None
    frames = [
        evaluate(QLearningAgent().load(MODEL_DIR / f"q_table_seed{s}.npy"), split, n_days, start_soc, env=env, final=True)
        for s in used
    ]
    name = (
        f"Q-learning (seed {used[0]})" if len(used) == 1 else f"Q-learning (mean of seeds {','.join(map(str, used))})"
    )
    mean = pd.concat(frames).groupby("date", sort=False).mean(numeric_only=True).reset_index()
    return name, mean


def ppo_label(model_path: Path) -> str:
    """E.g. "PPO (seed 42, 50k steps)" from the train_info.json next to the model, else "PPO"."""
    info_path = model_path.parent / "train_info.json"
    if not info_path.exists():
        return f"PPO ({model_path.parent.name})"
    info = json.loads(info_path.read_text())
    return f"PPO (seed {info['seed']}, {info['total_timesteps'] // 1000}k steps)"


def print_sanity_checks(per_day: pd.DataFrame, env: FlexHomeEnv, roundtrip: float, start_soc: float) -> None:
    """Checks that the reward design is not exploited (see README, MDP section)."""
    print("\nSanity checks")
    lp = per_day[per_day["strategy"] == LP_NAME]
    print(f"  LP mean end SoC: {lp['end_soc'].mean():.2f} (every day starts at {start_soc:.2f})")
    print(f"  Days the LP grid-charges in the last hour (23:00): {(lp['grid_charge_last_hour_kwh'] > 1e-6).sum()}"
          f" of {len(lp)} (total {lp['grid_charge_last_hour_kwh'].sum():.2f} kWh)")  # fmt: skip
    print("  Battery energy exported to the grid (kWh, all days, must be 0):")
    for name, g in per_day.groupby("strategy", sort=False):
        print(f"    {name:<34} {g['battery_export_kwh'].sum():.4f}")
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
    parser.add_argument("--final", action="store_true", help="required for --split test (one-time final evaluation)")
    parser.add_argument("--n-days", type=int, default=None, help="only the first N days (default: all)")
    parser.add_argument("--start-soc", type=float, default=0.5)
    parser.add_argument("--q-seeds", type=int, nargs="+", default=[42], help="Q-table seeds (averaged per day)")
    parser.add_argument("--ppo-model", type=Path, default=MODEL_DIR / "ppo_seed42" / "best_model.zip")
    args = parser.parse_args()

    cfg = load_config()
    df = load_hourly()
    env = FlexHomeEnv(data=df, split=args.split, config=cfg)
    strategies: dict[str, Any] = {
        REFERENCE: IdlePolicy(cfg),
        SELF_CONSUMPTION: SelfConsumptionPolicy(cfg),
        "PriceThreshold": PriceThresholdPolicy(cfg),
        "Q-learning": None,  # loaded from the saved Q-table(s)
        "PPO": args.ppo_model,  # SB3 .zip, played deterministically
        LP_NAME: LPOptimumPolicy(cfg),
    }
    frames = []
    for name, policy in strategies.items():
        t0 = time.perf_counter()
        if policy is None:
            q = evaluate_q_learning(args.q_seeds, args.split, args.n_days, args.start_soc, env)
            if q is None:
                continue
            name, res = q
        elif isinstance(policy, Path):
            if not policy.exists():
                print(f"WARNING: {policy} missing (run scripts/train_ppo.py)")
                continue
            name = ppo_label(policy)
            res = evaluate(policy, args.split, args.n_days, args.start_soc, env=env, final=args.final)
        else:
            res = evaluate(policy, args.split, args.n_days, args.start_soc, env=env, final=args.final)
        frames.append(res.assign(strategy=name))
        print(f"{name:<34} {len(res)} days in {time.perf_counter() - t0:.1f} s")
    per_day = pd.concat(frames, ignore_index=True)
    summary = summarise(per_day)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLE_DIR / f"baselines_{args.split}.csv", index=False, float_format="%.4f")
    per_day.to_csv(TABLE_DIR / f"baselines_{args.split}_days.csv", index=False, float_format="%.4f")
    print()
    print(
        f"Split {args.split}, start SoC {args.start_soc:.2f}. Net cost = bill + wear − value of stored-energy change."
    )
    print("Opt. gap = (strategy − LP) / (SelfConsumption − LP); Δ vs SC = per-day strategy − SelfConsumption.")
    print(format_table(summary))

    print_sanity_checks(per_day, env, cfg.battery.efficiency_roundtrip, args.start_soc)

    # Record every strategy in the project brain (val: val91 + val_unseen61), see brain/BRAIN.md.
    q_used = [s for s in args.q_seeds if (MODEL_DIR / f"q_table_seed{s}.npy").exists()]
    records: list[tuple[str, list[Any], list[int | None], list[str] | None]] = [
        (REFERENCE, [strategies[REFERENCE]], [None], None),
        (SELF_CONSUMPTION, [strategies[SELF_CONSUMPTION]], [None], None),
        ("PriceThreshold", [strategies["PriceThreshold"]], [None], None),
        ("Q-learning (tabular)", [QLearningAgent().load(MODEL_DIR / f"q_table_seed{s}.npy") for s in q_used],
         list(q_used), [str(MODEL_DIR / f"q_table_seed{s}.npy") for s in q_used]),
        (ppo_label(args.ppo_model), [args.ppo_model], [None], [str(args.ppo_model)]),
        ("LP optimum", [strategies[LP_NAME]], [None], None),
    ]  # fmt: skip
    for name, policies, seeds, paths in records:
        if not policies or (isinstance(policies[0], Path) and not policies[0].exists()):
            continue
        evaluate_strategy(name, policies, env, args.start_soc, seeds=seeds, script="scripts/evaluate_baselines.py",
                          model_paths=paths, final=args.final, note=f"split {args.split}")  # fmt: skip
    print("Recorded in brain/runs.jsonl (leaderboard refreshed).")

    best = largest_spread_day(df, env.days)
    env.reset(seed=0, options={"date": best.isoformat(), "soc": args.start_soc})
    lp = solve_env_day(env)
    title = f"LP optimum (perfect foresight) - {best:%a %d %b %Y} ({args.split} split)"
    path = plot_episode(lp.schedule, title, Path(FIG_DIR) / f"episode_lp_{best.isoformat()}.png")
    print(f"\nLP on {best}: bill {lp.cost_eur:.2f} €, net cost {lp.objective_eur:.2f} € ({lp.status}); saved {path}")
    print(f"Saved {TABLE_DIR / f'baselines_{args.split}.csv'}")


if __name__ == "__main__":
    main()
