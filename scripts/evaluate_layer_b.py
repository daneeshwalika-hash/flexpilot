"""Layer B baselines: EV rules + LP on the val split (val91 and val_unseen61), recorded in the project brain.

Usage: uv run python scripts/evaluate_layer_b.py [--split val]
Config configs/household_layer_b.yaml (battery + EV), start SoC 0.5 for battery and EV. Prints the baseline table and
sanity checks and saves results/layer_b_baselines.md. Reference for the gap / better-worse-equal counts: EV_Immediate.
"""

from __future__ import annotations

import argparse
from typing import Any

from flexpilot.baselines.ev_rules import EV_RULES, IDLE_EV_REFERENCE, idle_ev_reference
from flexpilot.baselines.lp_optimum import LPOptimumPolicy
from flexpilot.config import load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import LP_NAME, evaluate_strategy, evaluate_with_hours

CONFIG = PROJECT_ROOT / "configs" / "household_layer_b.yaml"
OUT = PROJECT_ROOT / "results" / "layer_b_baselines.md"
SCRIPT = "scripts/evaluate_layer_b.py"
EUR_DAYS_PER_YEAR = 365


def table(records: dict[str, dict[str, dict[str, Any]]], split: str) -> str:
    cols = ["Strategy", "Net cost €/day", "Opt. gap", "Better/worse/equal vs EV_Immediate", "Battery grid-charge kWh/day",
            "EV kWh/day (grid / PV)", "EV in NT hours", "EV shortfall kWh/day", "Departures below target"]  # fmt: skip
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, res in records.items():
        m = res[split]["metrics"]
        grid, pv = m["ev_charge_kwh_day"] - m["ev_pv_kwh_day"], m["ev_pv_kwh_day"]
        below = f"{m['ev_departures_below_target']:.0f} of {m['ev_departures']:.0f} ({m['ev_below_target_pct']:.0f} %)"
        lines.append(
            f"| {name} | {m['cost_eur_day_mean']:.3f} ± {m['cost_eur_day_std']:.3f} | {m['opt_gap']:.2f} | "
            f"{m['better']:.0f}/{m['worse']:.0f}/{m['equal']:.0f} | {m['grid_charge_kwh_day']:.2f} | "
            f"{m['ev_charge_kwh_day']:.1f} ({grid:.1f} / {pv:.1f}) | {100 * m['ev_nt_share']:.0f} % | "
            f"{m['ev_shortfall_kwh_day']:.2f} | {below} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    args = parser.parse_args()
    cfg = load_config(CONFIG)
    env = FlexHomeEnv(data=load_hourly(), split=args.split, config=cfg)
    strategies: dict[str, Any] = {
        IDLE_EV_REFERENCE: idle_ev_reference(cfg),
        **{name: cls(cfg) for name, cls in EV_RULES.items()},
        LP_NAME: LPOptimumPolicy(cfg),
    }
    records = {
        name: evaluate_strategy(name, [pol], env, 0.5, seeds=[None], script=SCRIPT, config_path=CONFIG,
                                note="Layer B baselines")  # fmt: skip
        for name, pol in strategies.items()
    }
    splits = [args.split] + (["val_unseen"] if args.split == "val" else [])
    text = ""
    for split in splits:
        n = records[LP_NAME][split]["n_days"]
        text += f"\n### {split} ({n} days)\n\n{table(records, split)}\n"
    sanity = sanity_checks(env, cfg, records, args.split)
    note = ("Layer B = battery + EV, start SoC 0.5 (battery and EV), deterministic rules. Net cost = bill + wear + EV "
            "shortfall penalty - terminal values. Opt. gap = (strategy - LP) / (EV_Immediate - LP). ± = std over days.")
    OUT.write_text(f"# Layer B baselines\n{text}\n{note}\n\n## Sanity checks\n\n{sanity}\n", encoding="utf-8")
    print(text)
    print(sanity)
    print(f"\nSaved {OUT}")


def sanity_checks(env: FlexHomeEnv, cfg: Any, records: dict[str, Any], split: str) -> str:
    """Trip energy vs charged energy, LP shortfall, headroom of EV_SmartCheapest to the LP."""
    days, hours = evaluate_with_hours(EV_RULES["EV_SmartCheapest"](cfg), env, 0.5)
    eta = cfg.ev.charging_efficiency
    stored = eta * days["ev_charge_kwh"].mean()
    trip = days["ev_trip_kwh"].mean()
    # Energy balance of the EV battery per day: stored energy = trip energy + change of the stored energy.
    end_soc = hours.groupby("date")["ev_soc"].last()
    delta = float((end_soc - cfg.ev.start_soc_eval).mean() * cfg.ev.capacity_kwh)
    lp = records[LP_NAME][split]["metrics"]
    smart = records["EV_SmartCheapest"][split]["metrics"]
    head = smart["cost_eur_day_mean"] - lp["cost_eur_day_mean"]
    lp_days, _ = evaluate_with_hours(LPOptimumPolicy(cfg), env, 0.5)
    lines = [
        f"- Average trip energy per day: {trip:.2f} kWh (weekday mean 7.2, weekend trips 50 %).",
        f"- EV_SmartCheapest: average charged energy stored in the EV battery {stored:.2f} kWh/day "
        f"(wallbox {days['ev_charge_kwh'].mean():.2f} kWh x efficiency {eta}); trip {trip:.2f} + EV SoC change {delta:+.2f} "
        f"= {trip + delta:.2f} kWh/day (energy balance, difference {stored - trip - delta:+.3f}).",
        f"- LP: average EV shortfall {lp_days['ev_shortfall_kwh'].mean():.4f} kWh/day, departures below target "
        f"{lp_days['ev_departures_below_target'].sum():.0f}.",
        f"- Headroom EV_SmartCheapest - LP: {head:.3f} €/day = {head * EUR_DAYS_PER_YEAR:.0f} €/year "
        f"({split}, {records[LP_NAME][split]['n_days']} days).",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
