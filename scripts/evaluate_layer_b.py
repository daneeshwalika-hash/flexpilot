"""Layer B baselines: EV rules + LP (+ LP without battery grid charging) on val91 and val_unseen61, recorded in the brain.

Usage: uv run python scripts/evaluate_layer_b.py
Config configs/household_layer_b.yaml (battery + EV). Start state: battery SoC 0.5 (as in Layer A); EV SoC at 00:00 =
clip(target - yesterday's trip energy / capacity, 0.1, 1) ("consistent EV start v2"). Reference for the gap and the
better/worse/equal counts: EV_Immediate. Prints the baseline table, the headroom decomposition and sanity checks and saves
results/layer_b_baselines.md. Asserts that the EV charges about as much energy as the trips use (±10 %).

Headroom decomposition (EV_SmartCheapest is the baseline to beat):
    total = EV_SmartCheapest - LP
    battery arbitrage part = LP_no_batt_grid - LP            (the LP without battery grid charging)
    EV / coordination part = EV_SmartCheapest - LP_no_batt_grid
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
NOTE = "consistent EV start v2"
LP_NO_GRID = "LP_no_batt_grid"
SMART = "EV_SmartCheapest"
GATE_EUR_DAY = 0.10  # below this headroom on val_unseen61, Layer B RL would have little to win
TOLERANCE = 0.10  # charged EV energy vs trip energy


def table(records: dict[str, dict[str, dict[str, Any]]], eta: float) -> str:
    cols = ["Strategy", "val91 €/day", "val_unseen61 €/day", "Opt. gap (vs EV_Immediate)", "EV charged kWh/day (wallbox / stored)",
            "Trip kWh/day", "EV in NT hours", "EV shortfall kWh/day", "Departures below target (val91)"]  # fmt: skip
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, res in records.items():
        v, u = res["val"]["metrics"], res["val_unseen"]["metrics"]
        below = f"{v['ev_departures_below_target']:.0f} of {v['ev_departures']:.0f}"
        lines.append(
            f"| {name} | {v['cost_eur_day_mean']:.3f} ± {v['cost_eur_day_std']:.3f} | "
            f"{u['cost_eur_day_mean']:.3f} ± {u['cost_eur_day_std']:.3f} | {v['opt_gap']:.2f} | "
            f"{v['ev_charge_kwh_day']:.1f} / {eta * v['ev_charge_kwh_day']:.1f} | {v['ev_trip_kwh_day']:.1f} | "
            f"{100 * v['ev_nt_share']:.0f} % | {v['ev_shortfall_kwh_day']:.2f} | {below} |"
        )
    return "\n".join(lines)


def cost(records: dict[str, Any], name: str, split: str) -> float:
    return float(records[name][split]["metrics"]["cost_eur_day_mean"])


def decomposition(records: dict[str, Any]) -> tuple[str, dict[str, float]]:
    lines, out = [], {}
    for split, label in (("val", "val91"), ("val_unseen", "val_unseen61")):
        total = cost(records, SMART, split) - cost(records, LP_NAME, split)
        battery = cost(records, LP_NO_GRID, split) - cost(records, LP_NAME, split)
        ev = cost(records, SMART, split) - cost(records, LP_NO_GRID, split)
        out[split] = total
        lines.append(
            f"- {label}: total headroom EV_SmartCheapest - LP = {total:.3f} €/day = {total * 365:.0f} €/year; "
            f"battery arbitrage (LP_no_batt_grid - LP) = {battery:.3f} €/day = {battery * 365:.0f} €/year; "
            f"EV / coordination (EV_SmartCheapest - LP_no_batt_grid) = {ev:.3f} €/day = {ev * 365:.0f} €/year."
        )
    return "\n".join(lines), out


def sanity(env: FlexHomeEnv, cfg: Any, strategies: dict[str, Any]) -> tuple[str, list[str]]:
    """Charged vs trip energy over val91 for every strategy (checked for the smart rule and the LP).

    Returns (text, failures). Also prints the mean EV SoC change and the terminal credit of that change, which is what
    the energy that is charged beyond the trips earns.
    """
    eta = cfg.ev.charging_efficiency
    lines, failures = [], []
    for name, policy in strategies.items():
        days, hours = evaluate_with_hours(policy, env, 0.5)
        stored, trip = eta * days["ev_charge_kwh"].mean(), days["ev_trip_kwh"].mean()
        end = hours.groupby("date")["ev_soc"].last().to_numpy()
        start = [env.nominal_ev_soc(d) for d in env.days]
        delta = float(((end - start) * cfg.ev.capacity_kwh).mean())
        ok = abs(stored - trip) <= TOLERANCE * trip
        credit = float(hours.groupby("date")["ev_terminal_correction_eur"].sum().mean())
        lines.append(f"- {name}: wallbox {days['ev_charge_kwh'].mean():.2f} kWh/day x {eta} = stored {stored:.2f} kWh/day "
                     f"vs trips {trip:.2f} kWh/day ({100 * (stored / trip - 1):+.1f} %), mean EV SoC change {delta:+.2f} kWh/day "
                     f"(terminal credit {credit:+.2f} €/day) - {'OK' if ok else 'OUTSIDE ±10 %'}")  # fmt: skip
        if name in (SMART, LP_NAME) and not ok:
            failures.append(f"{name}: EV stored {stored:.2f} kWh/day is not within ±10 % of the trip energy {trip:.2f} kWh/day")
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
    dec_text, totals = decomposition(records)
    gate = ""
    if totals["val_unseen"] < GATE_EUR_DAY:
        gate = (f"**GATE: the total headroom EV_SmartCheapest - LP on val_unseen61 is {totals['val_unseen']:.3f} €/day "
                f"(< {GATE_EUR_DAY} €/day): Layer B RL would have little to win.**\n\n")  # fmt: skip
    note = ("Layer B = battery + EV; battery SoC 0.5 at 00:00, EV SoC at 00:00 = clip(0.8 - yesterday's trip / 60 kWh, 0.1, 1) "
            "(0.8 if no trip yesterday); deterministic rules. Net cost = bill + wear + EV shortfall penalty - terminal values. "
            "Opt. gap = (strategy - LP) / (EV_Immediate - LP) on val91. ± = std over days. 'Trip' = energy the trips used.")
    alarm = "".join(f"**SANITY CHECK FAILED: {f}**\n\n" for f in failures)
    text = (f"# Layer B baselines (consistent EV start v2)\n\n{alarm}{gate}{table(records, cfg.ev.charging_efficiency)}\n\n{note}\n\n"
            f"## Headroom decomposition\n\n{dec_text}\n\n## Sanity checks (val91)\n\n{sanity_text}\n")  # fmt: skip
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {OUT}")
    # Fail loudly, but only after the results are recorded and saved.
    assert not failures, "; ".join(failures)


if __name__ == "__main__":
    main()
