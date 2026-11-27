"""Text histogram of the hours in which the LP optimum charges the battery from the grid, tariff v1 vs v2.

Usage: uv run python scripts/lp_grid_charge_hours.py [--layer A|B|both]
Plays the LP on the 91 val days (battery start SoC 0.5) twice on the same days and prices: with the current config
(tariff v2, official Netze BW 2026: NT 10-14, HT 17-22, all quarters) and with the old windows of tariff v1 (NT 01-05, HT 09-11 +
17-20, ST 9.31 ct, Q1 + Q4 only), rebuilt in memory for this comparison only. Per hour of the day it prints the kWh/day the
battery takes from the grid (grid -> battery, PV surplus excluded) and a bar. Saves results/lp_grid_charge_hours.md.
"""

from __future__ import annotations

import argparse
import dataclasses

import numpy as np

from flexpilot.baselines.lp_optimum import LPOptimumPolicy
from flexpilot.config import FeeWindow, HouseholdConfig, load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate_with_hours

CONFIGS = {"A": PROJECT_ROOT / "configs" / "household_default.yaml", "B": PROJECT_ROOT / "configs" / "household_layer_b.yaml"}
OUT = PROJECT_ROOT / "results" / "lp_grid_charge_hours.md"
BAR = 40


def v1_config(cfg: HouseholdConfig) -> HouseholdConfig:
    """The same household with the old (secondary-source) §14a tariff: NT 01-05, HT 09-11 + 17-20, Q1 + Q4 only."""
    nt, ht = (1, 2, 3, 4), (9, 10, 17, 18, 19)
    st = tuple(h for h in range(24) if h not in nt + ht)
    fee = dataclasses.replace(cfg.grid_fee, low=FeeWindow(0.0365, nt), standard=FeeWindow(0.0931, st),
                              high=FeeWindow(0.1190, ht), active_quarters=(1, 4))  # fmt: skip
    return dataclasses.replace(cfg, grid_fee=fee, tariff_version="netzebw_2026_v1")


def grid_charge_by_hour(cfg: HouseholdConfig) -> tuple[np.ndarray, float]:
    """kWh/day per hour of day the LP charges the battery from the grid (val split), and the mean net cost €/day."""
    env = FlexHomeEnv(data=load_hourly(), split="val", config=cfg)
    per_day, hourly = evaluate_with_hours(LPOptimumPolicy(cfg), env, 0.5)
    pv_surplus = (hourly["pv_kw"] - hourly["load_kw"]).clip(lower=0)  # grid part only: PV surplus fills the battery first
    grid = (hourly["battery_grid_kwh"] - pv_surplus).clip(lower=0).where(hourly["battery_grid_kwh"] > 1e-9, 0.0)
    by_hour = grid.groupby(hourly["hour"]).sum().reindex(range(24), fill_value=0.0) / len(env.days)
    return by_hour.to_numpy(), float(per_day["net_cost_eur"].mean())


def histogram(title: str, kwh: np.ndarray, cost: float, tiers: dict[int, str]) -> str:
    peak = max(float(kwh.max()), 1e-9)
    lines = [f"{title}: LP net cost {cost:.3f} €/day, grid charging {kwh.sum():.2f} kWh/day", "hour tier kWh/day"]
    for h in range(24):
        lines.append(f"{h:02d}   {tiers[h]}   {kwh[h]:5.3f} {'#' * round(BAR * kwh[h] / peak)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layer", choices=["A", "B", "both"], default="both")
    args = parser.parse_args()
    short = {"low": "NT", "standard": "ST", "high": "HT"}
    blocks: list[str] = []
    for layer in ("A", "B") if args.layer == "both" else (args.layer,):
        cfg2 = load_config(CONFIGS[layer])
        for cfg in (v1_config(cfg2), cfg2):
            kwh, cost = grid_charge_by_hour(cfg)
            tiers = {h: short[cfg.grid_fee.window_for(h, 1)] for h in range(24)}  # January windows (v1: Q1 active)
            blocks.append(histogram(f"Layer {layer}, tariff {cfg.tariff_version}", kwh, cost, tiers))
            nt_hours = [h for h in range(24) if tiers[h] == "NT"]
            blocks.append(f"  share of the grid charging in NT hours ({nt_hours[0]:02d}-{nt_hours[-1] + 1:02d}): "
                          f"{100 * kwh[nt_hours].sum() / max(kwh.sum(), 1e-9):.0f} %\n")  # fmt: skip
    text = "\n".join(blocks)
    print(text)
    OUT.write_text("# LP grid charging by hour (val, 91 days)\n\n```\n" + text + "\n```\n", encoding="utf-8")


if __name__ == "__main__":
    main()
