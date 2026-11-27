"""Text histogram of the hours in which the best RL agent per layer charges the battery from the grid (tariff v2).

Usage: uv run python scripts/rl_grid_charge_hours.py
Best v2 agents on val_unseen61: Layer A BC+PPO (150 ep), Layer B BC+PPO+Shield; 3 seeds averaged, val_unseen61.
Saves results/rl_grid_charge_hours.md. The test split is never touched.
"""

from __future__ import annotations

import numpy as np

from flexpilot.agents.shield import shielded
from flexpilot.config import load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import SB3Policy, evaluate_with_hours, grid_charge_by_hour, unseen_val_days

CASES = {
    "A": ("household_default.yaml", "bc_ppo_e150", False, "BC+PPO (150 ep)"),
    "B": ("household_layer_b.yaml", "bc_ppo_layer_b", True, "BC+PPO (Layer B)+Shield"),
}
BAR = 40


def main() -> None:
    blocks: list[str] = []
    short = {"low": "NT", "standard": "ST", "high": "HT"}
    for layer, (cfg_file, folder, shield, label) in CASES.items():
        cfg = load_config(PROJECT_ROOT / "configs" / cfg_file)
        env = FlexHomeEnv(data=load_hourly(), split="val", config=cfg)
        unseen = {d.isoformat() for d in unseen_val_days(env)}
        total, total91 = np.zeros(24), np.zeros(24)
        for seed in (0, 1, 2):
            pol = SB3Policy(PROJECT_ROOT / "results" / "models" / folder / f"bc_ppo_seed{seed}" / "best_model.zip", "PPO")
            _, hourly = evaluate_with_hours(shielded(pol, cfg) if shield else pol, env, 0.5)
            total += grid_charge_by_hour(hourly[hourly["date"].isin(unseen)]) / 3  # same function as the tables
            total91 += grid_charge_by_hour(hourly) / 3
        peak = max(float(total.max()), 1e-9)
        nt = [h for h in range(24) if cfg.grid_fee.window_for(h, 1) == "low"]
        lines = [f"Layer {layer}, {label}, 3 seeds: grid charging {total.sum():.2f} kWh/day "
                 f"(val_unseen61; all 91 val days: {total91.sum():.2f})",
                 f"  share in NT hours ({nt[0]:02d}-{nt[-1] + 1:02d}): {100 * total[nt].sum() / max(total.sum(), 1e-9):.0f} %",
                 "hour tier kWh/day"]  # fmt: skip
        for h in range(24):
            lines.append(f"{h:02d}   {short[cfg.grid_fee.window_for(h, 1)]}   {total[h]:5.3f} {'#' * round(BAR * total[h] / peak)}")
        blocks.append("\n".join(lines) + "\n")
    text = "\n".join(blocks)
    print(text)
    (PROJECT_ROOT / "results" / "rl_grid_charge_hours.md").write_text(
        "# Best RL agent: grid charging by hour (val_unseen61, tariff v2)\n\n```\n" + text + "\n```\n", encoding="utf-8")


if __name__ == "__main__":
    main()
