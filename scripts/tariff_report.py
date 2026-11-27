"""v1 vs v2 table per layer from the brain (runs.jsonl): every strategy on val_unseen61.

Usage: uv run python scripts/tariff_report.py [--split val_unseen]
v1 = best record without ``tariff_version`` (old secondary-source §14a windows), v2 = best record of the current tariff.
Columns: net cost €/day, optimality gap (relative to each tariff's own reference and LP), battery grid charging kWh/day
and, for Layer B, missed departures (mean over seeds) and EV shortfall. Saves results/tariff_v1_vs_v2_<split>.md.
"""

from __future__ import annotations

import argparse
from typing import Any

from flexpilot import brain
from flexpilot.data.loaders import PROJECT_ROOT


def pick(layer: str, split: str, tariff: str) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for r in brain.load_runs():
        if r["split"] != split or r.get("layer", "A") != layer or r.get("design") != brain.LAYER_DESIGN[layer]:
            continue
        if r.get("tariff_version", brain.OLD_TARIFF) != tariff:
            continue
        cur = best.get(r["strategy"])
        if cur is None or r["metrics"]["cost_eur_day_mean"] < cur["metrics"]["cost_eur_day_mean"]:
            best[r["strategy"]] = r
    return brain.regap(best, layer)


def cell(r: dict[str, Any] | None, key: str, fmt: str = ".3f") -> str:
    if r is None or key not in r["metrics"]:
        return "-"
    m = r["metrics"]
    seeds = len([s for s in r["seeds"] if s is not None])
    text = f"{m[key]:{fmt}}"
    return text + (f" ± {m['cost_eur_day_std']:{fmt}}" if key == "cost_eur_day_mean" and seeds > 1 else "")


def table(layer: str, split: str) -> str:
    v1, v2 = pick(layer, split, brain.OLD_TARIFF), pick(layer, split, brain.current_tariff())
    names = sorted(set(v1) | set(v2), key=lambda n: (v2.get(n) or v1[n])["metrics"]["cost_eur_day_mean"])
    cols = ["Strategy", "v1 €/day", "v2 €/day", "Δ v2-v1", "v1 gap", "v2 gap", "v1 grid kWh/day", "v2 grid kWh/day"]
    if layer == "B":
        cols += ["v2 missed departures/seed-mean", "v2 EV shortfall kWh/day"]
    rows = []
    for n in names:
        a, b = v1.get(n), v2.get(n)
        d = f"{b['metrics']['cost_eur_day_mean'] - a['metrics']['cost_eur_day_mean']:+.3f}" if a and b else "-"
        row = [n, cell(a, "cost_eur_day_mean"), cell(b, "cost_eur_day_mean"), d, cell(a, "opt_gap", ".2f"), cell(b, "opt_gap", ".2f"),
               cell(a, "grid_charge_kwh_day", ".2f"), cell(b, "grid_charge_kwh_day", ".2f")]  # fmt: skip
        if layer == "B":
            row += [cell(b, "ev_departures_below_target", ".1f"), cell(b, "ev_shortfall_kwh_day", ".2f")]
        rows.append("| " + " | ".join(row) + " |")
    title = "Layer A (battery)" if layer == "A" else "Layer B (battery + EV)"
    head = f"**{title}, {split}** (v1 = old §14a windows, v2 = Netze BW 2026; gap = (agent - LP) / (strongest rule - LP) per tariff: SelfConsumption (A), EV_SmartPV_dayplan (B) = 1.00)"
    return "\n".join([head, "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols), *rows, ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val_unseen", choices=["val", "val_unseen"])
    args = parser.parse_args()
    text = "\n".join(table(layer, args.split) for layer in ("A", "B"))
    out = PROJECT_ROOT / "results" / f"tariff_v1_vs_v2_{args.split}.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
