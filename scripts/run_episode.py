"""Run one FlexHomeEnv episode with a simple policy and save a 3-panel figure.

Usage:
    uv run python scripts/run_episode.py --policy random --split val
    uv run python scripts/run_episode.py --policy idle --date 2025-11-12 --split val
If --date is missing, the day of the split with the largest day-ahead price spread is used.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly, split_days
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import IDLE_ACTION
from flexpilot.eval.plots import plot_episode

FIG_DIR = PROJECT_ROOT / "results" / "figures"


def largest_spread_day(df: pd.DataFrame, days: list[dt.date]) -> dt.date:
    """Day with the largest max-min day-ahead price spread among ``days``."""
    sub = df[df["ts_local"].dt.date.isin(days)]
    price = sub["price_eur_kwh"].groupby(sub["ts_local"].dt.date)
    return (price.max() - price.min()).idxmax()


def run_episode(env: FlexHomeEnv, policy: str, date: dt.date, soc: float, seed: int) -> pd.DataFrame:
    """Play one day with the 'random' or 'idle' policy and return the episode history."""
    env.reset(seed=seed, options={"date": date.isoformat(), "soc": soc})
    env.action_space.seed(seed)
    terminated = truncated = False
    while not (terminated or truncated):
        action = env.action_space.sample() if policy == "random" else IDLE_ACTION
        _, _, terminated, truncated, _ = env.step(action)
    return env.episode_history()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=["random", "idle"], required=True)
    parser.add_argument("--date", type=dt.date.fromisoformat, default=None)
    parser.add_argument("--split", default="val", choices=["train", "val", "test", "all"])
    parser.add_argument("--soc", type=float, default=0.5, help="start SoC (default 0.5)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    df = load_hourly()
    env = FlexHomeEnv(data=df, split=args.split)
    date = args.date or largest_spread_day(df, split_days(df, args.split))
    hist = run_episode(env, args.policy, date, args.soc, args.seed)

    cost = hist["cost_eur"].sum()
    title = f"{args.policy} policy - {date:%a %d %b %Y} ({args.split} split)"
    path = plot_episode(hist, title, args.out_dir / f"episode_{args.policy}_{date.isoformat()}.png")
    print(
        f"policy={args.policy} date={date} cost={cost:.2f} EUR wear={hist['wear_eur'].sum():.2f} EUR "
        f"terminal_correction={hist['terminal_correction_eur'].sum():+.2f} EUR return={hist['reward'].sum():.2f} "
        f"soc_end={hist['soc'].iloc[-1]:.2f} clipped_steps={int(hist['clipped'].sum())}"
    )
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
