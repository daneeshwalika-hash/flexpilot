"""Combined BC + PPO result table (val91 and val_unseen61), built from the project brain.

Usage: uv run python scripts/bc_ppo_table.py
Takes the latest brain record of each strategy per split and writes results/bc_ppo_val.md.
"""

from __future__ import annotations

from typing import Any

from flexpilot import brain
from flexpilot.data.loaders import PROJECT_ROOT

OUT = PROJECT_ROOT / "results" / "bc_ppo_val.md"
ROWS = [
    ("SelfConsumption", "SelfConsumption"),
    ("PPO ent0 (3 seeds)", "PPO 500k ent_coef=0"),
    ("Mode expert", "Mode expert (LP -> modes)"),
    ("BC-only (30 ep)", "BC-only (30 ep)"),
    ("BC+PPO (30 ep)", "BC+PPO (30 ep)"),
    ("BC-only (150 ep)", "BC-only (150 ep)"),
    ("BC+PPO (150 ep)", "BC+PPO (150 ep)"),
    ("LP optimum", "LP optimum"),
]


def latest(runs: list[dict[str, Any]], strategy: str, split: str) -> dict[str, Any] | None:
    hits = [r for r in runs if r["strategy"] == strategy and r["split"] == split]
    return hits[-1] if hits else None


def cell(r: dict[str, Any] | None) -> str:
    if r is None:
        return "-"
    m = r["metrics"]
    return f"{m['cost_eur_day_mean']:.3f} ± {m['cost_eur_day_std']:.3f}"


def main() -> None:
    runs = brain.load_runs()
    lines = ["| Strategy | val91 €/day | val_unseen61 €/day | Opt. gap (val91) | Better/worse/equal vs SC (val91) | Grid-charge kWh/day (val91) |",
             "|---|---:|---:|---:|---:|---:|"]  # fmt: skip
    for label, strategy in ROWS:
        v, u = latest(runs, strategy, "val"), latest(runs, strategy, "val_unseen")
        if v is None:
            continue
        m = v["metrics"]
        multi = m["std_over"] == "seeds"
        gap = f"{m['opt_gap']:.2f}" + (f" ± {m['opt_gap_std']:.2f}" if multi else "")
        grid = f"{m['grid_charge_kwh_day']:.2f}" + (f" ± {m['grid_charge_kwh_day_std']:.2f}" if multi else "")
        fmt = "{:.1f}" if multi else "{:.0f}"
        bwe = "/".join(fmt.format(m[k]) for k in ("better", "worse", "equal"))
        lines.append(f"| {label} | {cell(v)} | {cell(u)} | {gap} | {bwe} | {grid} |")
    note = ("Net cost = bill + wear - terminal value, start SoC 0.5, deterministic policies. val91 = all 91 val days; "
            "val_unseen61 = the 61 val days NOT used by the EvalCallback for checkpoint selection. ± is the std over "
            "seeds for multi-seed rows (PPO ent0, BC+PPO) and over days for single policies. "
            "Opt. gap = (strategy - LP) / (SelfConsumption - LP).")  # fmt: skip
    text = "\n".join(lines) + "\n\n" + note + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
