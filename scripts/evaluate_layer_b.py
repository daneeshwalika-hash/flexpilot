"""Layer B baselines: EV rules + LP (+ LP without battery grid charging) on val91 and val_unseen61, recorded in the brain.

Usage: uv run python scripts/evaluate_layer_b.py
Config configs/household_layer_b.yaml (battery + EV). Start state: battery SoC 0.5 (as in Layer A); EV SoC at 00:00 =
clip(target - yesterday's trip energy / capacity, 0.1, 1) ("consistent EV start v2"). Reference for the gap and the
better/worse/equal counts: EV_SmartPV_dayplan. Prints the baseline table, the headroom decomposition and sanity checks and saves
results/layer_b_baselines.md. Asserts that the EV charges about as much energy as the trips use (±10 %).

Headroom decomposition (the best rule = cheapest rule on val_unseen61 is the baseline to beat):
    total = best rule - LP
    battery arbitrage part = LP_no_batt_grid - LP            (the LP without battery grid charging)
    EV / coordination part = best rule - LP_no_batt_grid

Two sanity checks (replace the old "charged = trips ± 10 %" check, which the 3 whole-hour modes cannot meet):
    (a) energy balance: stored EV energy = trip energy + EV SoC change (tolerance 0.01 kWh/day);
    (b) the mean daily EV SoC rise is at most one FAST hour of stored energy (wallbox power x efficiency).
The terminal value is unchanged: surplus energy is energy that does not have to be bought tomorrow.
"""

from __future__ import annotations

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
NOTE = "v3 strongest rule"
LP_NO_GRID = "LP_no_batt_grid"
RULE_NAMES = tuple(EV_RULES)
GATE_EUR_DAY = 0.10  # below this headroom on val_unseen61, Layer B RL would have little to win
BALANCE_TOL_KWH = 0.01  # check (a), kWh/day
# Check (b) is enforced for these. Not for EV_Immediate / EV_SmartPV, which recharge to the target every evening (or on
# every day) by design and are therefore known to rise above one FAST hour; their value is reported.
CHECKED = ("EV_PVFirst", "EV_SmartCheapest", "EV_SmartPV_dayplan", "LP optimum", "LP_no_batt_grid")


def table(records: dict[str, dict[str, dict[str, Any]]], eta: float) -> str:
    cols = ["Strategy", "val91 €/day", "val_unseen61 €/day", "Opt. gap (EV_SmartPV_dayplan = 1)", "EV charged kWh/day (wallbox / stored)",
            "Trip kWh/day", "EV from PV kWh/day", "EV in NT hours", "EV shortfall kWh/day", "Departures below target (val91)"]  # fmt: skip
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, res in records.items():
        v, u = res["val"]["metrics"], res["val_unseen"]["metrics"]
        below = f"{v['ev_departures_below_target']:.0f} of {v['ev_departures']:.0f}"
        lines.append(
            f"| {name} | {v['cost_eur_day_mean']:.3f} ± {v['cost_eur_day_std']:.3f} | "
            f"{u['cost_eur_day_mean']:.3f} ± {u['cost_eur_day_std']:.3f} | {v['opt_gap']:.2f} | "
            f"{v['ev_charge_kwh_day']:.1f} / {eta * v['ev_charge_kwh_day']:.1f} | {v['ev_trip_kwh_day']:.1f} | "
            f"{v['ev_pv_kwh_day']:.2f} | {100 * v['ev_nt_share']:.0f} % | {v['ev_shortfall_kwh_day']:.2f} | {below} |"
        )
    return "\n".join(lines)


def cost(records: dict[str, Any], name: str, split: str) -> float:
    return float(records[name][split]["metrics"]["cost_eur_day_mean"])


def best_rule(records: dict[str, Any]) -> str:
    """The cheapest rule on val_unseen61: the baseline to beat."""
    return min(RULE_NAMES, key=lambda n: cost(records, n, "val_unseen"))


def decomposition(records: dict[str, Any], rule: str) -> tuple[str, dict[str, float]]:
    lines, out = [f"Best rule (cheapest on val_unseen61): **{rule}**.", ""], {}
    for split, label in (("val", "val91"), ("val_unseen", "val_unseen61")):
        total = cost(records, rule, split) - cost(records, LP_NAME, split)
        battery = cost(records, LP_NO_GRID, split) - cost(records, LP_NAME, split)
        ev = cost(records, rule, split) - cost(records, LP_NO_GRID, split)
        out[split] = total
        lines.append(
            f"- {label}: total headroom {rule} - LP = {total:.3f} €/day = {total * 365:.0f} €/year; "
            f"battery arbitrage (LP_no_batt_grid - LP) = {battery:.3f} €/day = {battery * 365:.0f} €/year; "
            f"EV / coordination ({rule} - LP_no_batt_grid) = {ev:.3f} €/day = {ev * 365:.0f} €/year."
        )
    return "\n".join(lines), out


def sanity(env: FlexHomeEnv, cfg: Any, strategies: dict[str, Any]) -> tuple[str, list[str]]:
    """Energy balance (a) and SoC-rise bound (b) over val91 for every strategy; returns (text, failures).

    (a) is a hard check for every strategy; (b) is enforced for the price-aware strategies in ``CHECKED`` and only
    reported for the dumb ones (EV_Immediate charges up to the target on every day, also without a trip).
    """
    eta, cap = cfg.ev.charging_efficiency, cfg.ev.capacity_kwh
    one_fast_hour = eta * cfg.ev.max_power_kw
    lines, failures = [], []
    for name, policy in strategies.items():
        days, hours = evaluate_with_hours(policy, env, 0.5)
        stored, trip = eta * days["ev_charge_kwh"].mean(), days["ev_trip_kwh"].mean()
        end = hours.groupby("date")["ev_soc"].last().to_numpy()
        delta = float(((end - [env.nominal_ev_soc(d) for d in env.days]) * cap).mean())
        balance = stored - trip - delta
        ok_a, ok_b = abs(balance) <= BALANCE_TOL_KWH, delta <= one_fast_hour
        credit = float(hours.groupby("date")["ev_terminal_correction_eur"].sum().mean())
        lines.append(f"- {name}: (a) stored {stored:.2f} - trips {trip:.2f} - SoC change {delta:+.2f} = {balance:+.4f} kWh/day "
                     f"{'OK' if ok_a else 'FAIL'}; (b) SoC rise {delta:+.2f} <= {one_fast_hour:.1f} kWh (one FAST hour) "
                     f"{'OK' if ok_b else ('FAIL' if name in CHECKED else 'above, not enforced')}; terminal credit {credit:+.2f} €/day")  # fmt: skip
        if not ok_a:
            failures.append(f"{name}: energy balance off by {balance:+.4f} kWh/day")
        if name in CHECKED and not ok_b:
            failures.append(f"{name}: mean EV SoC rise {delta:+.2f} kWh/day exceeds one FAST hour ({one_fast_hour:.1f} kWh)")
    return "\n".join(lines), failures


def main() -> None:
    cfg = load_config(CONFIG)
    env = FlexHomeEnv(data=load_hourly(), split="val", config=cfg)
    strategies: dict[str, Any] = {
        IDLE_EV_REFERENCE: idle_ev_reference(cfg),
        **{name: cls(cfg) for name, cls in EV_RULES.items()},
        LP_NAME: LPOptimumPolicy(cfg),
        LP_NO_GRID: LPOptimumPolicy(cfg, battery_grid_charge=False),
    }
    sanity_text, failures = sanity(env, cfg, strategies)
    records = {
        name: evaluate_strategy(name, [pol], env, 0.5, seeds=[None], script=SCRIPT, config_path=CONFIG, note=NOTE)
        for name, pol in strategies.items()
    }
    rule = best_rule(records)
    dec_text, totals = decomposition(records, rule)
    gate = ""
    if totals["val_unseen"] < GATE_EUR_DAY:
        gate = (f"**GATE: the total headroom {rule} - LP on val_unseen61 is {totals['val_unseen']:.3f} €/day "
                f"(< {GATE_EUR_DAY} €/day): Layer B RL would have little to win.**\n\n")  # fmt: skip
    note = ("Layer B = battery + EV; battery SoC 0.5 at 00:00, EV SoC at 00:00 = clip(0.8 - yesterday's trip / 60 kWh, 0.1, 1) "
            "(0.8 if no trip yesterday); deterministic rules. Net cost = bill + wear + EV shortfall penalty - terminal values. "
            "Opt. gap = (strategy - LP) / (EV_SmartPV_dayplan - LP) on val91 (strongest rule = 1.00, LP = 0.00). ± = std over days. 'Trip' = energy the trips used.")
    alarm = "".join(f"**SANITY CHECK FAILED: {f}**\n\n" for f in failures)
    text = (f"# Layer B baselines (v3: strongest rule)\n\n{alarm}{gate}{table(records, cfg.ev.charging_efficiency)}\n\n{note}\n\n"
            f"## Headroom decomposition\n\n{dec_text}\n\n## Sanity checks (val91)\n\n{sanity_text}\n")  # fmt: skip
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {OUT}")
    # Fail loudly, but only after the results are recorded and saved.
    assert not failures, "; ".join(failures)


if __name__ == "__main__":
    main()
