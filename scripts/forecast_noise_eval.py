"""Forecast-noise robustness on val_unseen61 (evaluation only, tariff v2): noise 0 / 10 / 25 %.

Usage: uv run python scripts/forecast_noise_eval.py [--no-record]
Writes results/forecast_noise.md and results/figures/forecast_noise_layer_{a,b}.png/.svg. Agents are recorded in the
brain (strategy "<name> [noise x.xx]", field noise_level; such records never enter the leaderboard).
"""

from __future__ import annotations

import argparse

import numpy as np

from flexpilot import brain
from flexpilot.analysis.forecast_noise import LAYERS, NOISE_LEVELS, TRAIN_NOISE, LayerResult, figure, run_layer, tables
from flexpilot.data.loaders import PROJECT_ROOT

OUT = PROJECT_ROOT / "results" / "forecast_noise.md"
SCRIPT = "scripts/forecast_noise_eval.py"


def record(res: LayerResult) -> None:
    spec = res.spec
    cfg_path = PROJECT_ROOT / "configs" / spec.config
    lp, ref = float(res.lp.mean()), float(res.rules[spec.rules[0]].cost.mean())
    for a in spec.agents:
        for lv in NOISE_LEVELS:
            runs = res.agents[(a.name, lv)]
            c = res.seed_costs(a.name, lv)
            metrics = {"cost_eur_day_mean": float(c.mean()), "cost_eur_day_std": float(c.std(ddof=1)), "std_over": "seeds",
                       "opt_gap": (float(c.mean()) - lp) / (ref - lp), "reference": spec.rules[0], "noise_level": lv,
                       "ev_departures_below_target": float(np.mean([r.misses for r in runs]))}  # fmt: skip
            per_seed = [{"seed": s, "cost_eur_day": float(r.cost.mean()), "ev_departures_below_target": r.misses}
                        for s, r in zip(a.seeds, runs, strict=True)]  # fmt: skip
            brain.record_run(strategy=f"{a.name} [noise {lv:.2f}]", split="val_unseen", n_days=len(res.dates), start_soc=0.5,
                             seeds=list(a.seeds), metrics=metrics, per_seed=per_seed, script=SCRIPT, config_path=cfg_path,
                             model_path=[str(p) for p in a.paths], layer=spec.layer, design=brain.LAYER_DESIGN[spec.layer],
                             tariff_version="netzebw_2026_v2", noise_level=lv,
                             note="forecast-noise robustness; noise seeds 0-4 averaged per day (level 0: one pass); evaluation only")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args()
    parts = ["# Forecast-noise robustness (val_unseen61, tariff netzebw_2026_v2)\n",
             "Evaluation only. Noise = std of multiplicative Gaussian noise on the FUTURE PV and load values in the observation "
             f"(prices exact, \"now\" exact). All agents were trained with {TRAIN_NOISE:.0%} noise. Levels > 0: mean over noise seeds 0-4 per day "
             "(the env reset seed); ± is the std over model seeds (3 per agent). Rules use no forecast (measured PV/load now, exact "
             "day-ahead prices), so they are identical at every level; the LP has perfect foresight. Layer B agents run behind the EV safety shield. "
             "Gap = (cost - LP) / (strongest rule - LP). Paired CI: per-day bootstrap, 10,000 resamples, seed 0.\n"]  # fmt: skip
    for layer in LAYERS:
        res = run_layer(layer)
        if not args.no_record:
            record(res)
        figure(res, PROJECT_ROOT / "results" / "figures" / f"forecast_noise_layer_{layer.lower()}")
        parts.append(f"## Layer {layer}\n\n{tables(res)}")
    if not args.no_record:
        brain.render_leaderboard()
    OUT.write_text("\n".join(parts) + "\n@@INTERPRETATION@@\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
