"""PPO exploration experiment: compare entropy coefficients (ent_coef) over several seeds.

Usage (after training results/models/ppo_ent<ent>_seed<seed>/ with scripts/train_ppo.py):
    uv run python scripts/compare_ppo_ent_coef.py --ent-coefs 0.0 0.01 --seeds 42 43 44

Plays every best_model.zip deterministically on all val days (start SoC 0.5, seed 0) next to
SelfConsumption and the LP optimum. Per ent_coef the per-seed results are summarised as
mean ± std over the seeds (std with ddof=1): net cost €/day, optimality gap, paired Δ vs
SelfConsumption, better/worse/equal days, cycles/day, grid-charged kWh/day and the share of hours
that really charged from the grid (grid -> battery > 0) per §14a window NT / ST / HT.

Saves results/tables/ppo_ent_coef_val.csv (summary; per-run rows in
ppo_ent_coef_val_runs.csv) and results/figures/ppo_ent_coef_curves.png (val cost on the 30
fixed val days vs training steps, mean ± std over the seeds, SelfConsumption and LP dashed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flexpilot.agents.train_ppo import MODELS_DIR, model_dir  # noqa: E402
from flexpilot.baselines.lp_optimum import LPOptimumPolicy  # noqa: E402
from flexpilot.baselines.rules import SelfConsumptionPolicy  # noqa: E402
from flexpilot.config import load_config  # noqa: E402
from flexpilot.data.loaders import PROJECT_ROOT  # noqa: E402
from flexpilot.data.splits import Split, load_hourly  # noqa: E402
from flexpilot.env import FlexHomeEnv  # noqa: E402
from flexpilot.eval.evaluate import evaluate, evaluate_strategy, evaluate_with_hours, fixed_val_days, run_metrics  # noqa: E402
from flexpilot.eval.plots import CHARGE, DISCHARGE, INK_2, LOAD, SOC, _style  # noqa: E402

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
SC, LP = "SelfConsumption", "LP optimum"
LINE_COLORS = (SOC, LOAD, CHARGE)  # one per ent_coef
METRICS = (
    "net_cost_eur_day", "optimality_gap", "diff_vs_sc_eur_day", "days_better", "days_worse", "days_equal",
    "cycles_day", "grid_charge_kwh_day", "grid_charge_share_NT", "grid_charge_share_ST", "grid_charge_share_HT",
)  # fmt: skip


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and std (ddof=1) over the seeds of every metric, one row per strategy."""
    rows = []
    for strategy, g in runs.groupby("strategy", sort=False):
        row: dict[str, Any] = {"strategy": strategy, "seeds": len(g)}
        for m in METRICS:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std"] = g[m].std(ddof=1) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def format_table(s: pd.DataFrame) -> str:
    def pm(m: str, fmt: str, scale: float = 1.0) -> list[str]:
        std_fmt = fmt.lstrip("+")  # a std has no sign
        return [
            f"{a * scale:{fmt}} ± {b * scale:{std_fmt}}" for a, b in zip(s[f"{m}_mean"], s[f"{m}_std"], strict=True)
        ]

    out = pd.DataFrame(
        {
            "Strategy": s["strategy"],
            "Seeds": s["seeds"],
            "Net cost €/day": pm("net_cost_eur_day", ".3f"),
            "Opt. gap": pm("optimality_gap", ".2f"),
            "Δ vs SC €/day": pm("diff_vs_sc_eur_day", "+.3f"),
            "Better/worse/equal vs SC": [
                f"{b:.1f}/{w:.1f}/{e:.1f}"
                for b, w, e in zip(s["days_better_mean"], s["days_worse_mean"], s["days_equal_mean"], strict=True)
            ],
            "Cycles/day": pm("cycles_day", ".2f"),
            "Grid kWh/day": pm("grid_charge_kwh_day", ".2f"),
            "Grid-charge hours NT %": pm("grid_charge_share_NT", ".1f", 100),
            "ST %": pm("grid_charge_share_ST", ".1f", 100),
            "HT %": pm("grid_charge_share_HT", ".1f", 100),
        }
    )
    return out.to_string(index=False)


def load_curve(path: Path) -> pd.Series:
    """EvalCallback curve (steps -> val net cost €/day) from a run's train_info.json."""
    curve = json.loads((path / "train_info.json").read_text())["curve"]
    return pd.Series({int(s): float(c) for s, c in curve})


def plot_curves(curves: dict[float, list[pd.Series]], sc_cost: float, lp_cost: float, path: Path) -> Path:
    """Val cost vs steps: mean ± std over seeds per ent_coef; SC and LP as dashed reference lines."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    _style(ax)
    for color, (ent, series) in zip(LINE_COLORS, curves.items(), strict=False):
        df = pd.concat(series, axis=1).sort_index()
        steps = df.index.to_numpy() / 1000
        mean, std = df.mean(axis=1).to_numpy(), df.std(axis=1, ddof=1).fillna(0).to_numpy()
        ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.18, lw=0)
        ax.plot(steps, mean, color=color, lw=2, label=f"PPO ent_coef = {ent:g} (mean ± std, {len(series)} seeds)")
    ax.axhline(sc_cost, color=DISCHARGE, lw=1.6, ls="--", label=f"SelfConsumption ({sc_cost:.3f} €)")
    ax.axhline(lp_cost, color=CHARGE, lw=1.6, ls="--", label=f"LP optimum, perfect foresight ({lp_cost:.3f} €)")
    ax.set_xlabel("Training steps (thousands)", color=INK_2)
    ax.set_ylabel("Val net cost €/day (30 fixed days)", color=INK_2)
    ax.set_title("PPO exploration: entropy coefficient (ent_coef), learning curves (Lernkurven)", loc="left")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ent-coefs", type=float, nargs="+", default=[0.0, 0.01])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--final", action="store_true", help="required for --split test (one-time final evaluation)")
    args = parser.parse_args()
    split: Split = args.split

    cfg = load_config()
    env = FlexHomeEnv(data=load_hourly(), split=split, config=cfg)
    sc_days, sc_hours = evaluate_with_hours(SelfConsumptionPolicy(cfg), env, final=args.final)
    lp_days, lp_hours = evaluate_with_hours(LPOptimumPolicy(cfg), env, final=args.final)
    sc = sc_days.set_index("date")["net_cost_eur"]
    lp_mean = float(lp_days["net_cost_eur"].mean())

    rows = [
        {"strategy": SC, "ent_coef": np.nan, "seed": np.nan, **run_metrics(sc_days, sc_hours, sc, lp_mean, cfg)},
        {"strategy": LP, "ent_coef": np.nan, "seed": np.nan, **run_metrics(lp_days, lp_hours, sc, lp_mean, cfg)},
    ]
    curves: dict[float, list[pd.Series]] = {}
    for ent in args.ent_coefs:
        for seed in args.seeds:
            path = model_dir(seed, MODELS_DIR, ent_coef=ent)
            if not (path / "best_model.zip").exists():
                print(f"WARNING: {path / 'best_model.zip'} missing (run scripts/train_ppo.py --ent-coef {ent})")
                continue
            days, hours = evaluate_with_hours(path / "best_model.zip", env, final=args.final)
            rows.append({"strategy": f"PPO ent_coef={ent:g}", "ent_coef": ent, "seed": seed,
                         **run_metrics(days, hours, sc, lp_mean, cfg)})  # fmt: skip
            curves.setdefault(ent, []).append(load_curve(path))
    runs = pd.DataFrame(rows)
    summary = summarise(runs)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLE_DIR / f"ppo_ent_coef_{split}.csv", index=False, float_format="%.4f")
    runs.to_csv(TABLE_DIR / f"ppo_ent_coef_{split}_runs.csv", index=False, float_format="%.4f")

    print(f"Split {split}, {len(env.days)} days, start SoC 0.50; PPO = best_model.zip per run, mean ± std over seeds.")
    print("Opt. gap = (strategy − LP) / (SelfConsumption − LP). Grid-charge hours = hours with grid → battery > 0,")
    print(
        "as % of all hours of that §14a window (NT 01–05 h, HT 09–11 h + 17–20 h, ST otherwise; Q4 = Modul 3 active)."
    )
    print(format_table(summary))
    print("\nPer run (net cost €/day):")
    ppo = runs.dropna(subset=["seed"])
    print(
        ppo.pivot(index="ent_coef", columns="seed", values="net_cost_eur_day").to_string(float_format="{:.3f}".format)
    )

    # Record in the project brain (val: val91 + val_unseen61): SC, LP and PPO per ent_coef (all seeds together).
    kw: dict[str, Any] = {"script": "scripts/compare_ppo_ent_coef.py", "final": args.final, "note": f"split {split}"}
    evaluate_strategy(SC, [SelfConsumptionPolicy(cfg)], env, seeds=[None], **kw)
    evaluate_strategy(LP, [LPOptimumPolicy(cfg)], env, seeds=[None], **kw)
    for ent in args.ent_coefs:
        found = [(seed, model_dir(seed, MODELS_DIR, ent_coef=ent)) for seed in args.seeds]
        found = [(seed, p) for seed, p in found if (p / "best_model.zip").exists()]
        if found:
            steps = json.loads((found[0][1] / "train_info.json").read_text())["total_timesteps"] // 1000
            evaluate_strategy(f"PPO {steps}k ent_coef={ent:g}", [p / "best_model.zip" for _, p in found], env,
                              seeds=[seed for seed, _ in found], model_paths=[str(p / "best_model.zip") for _, p in found],
                              **kw)  # fmt: skip
    print("Recorded in brain/runs.jsonl (leaderboard refreshed).")

    val_dates = fixed_val_days(env)
    sc30 = float(evaluate(SelfConsumptionPolicy(cfg), env=env, dates=val_dates)["net_cost_eur"].mean())
    lp30 = float(evaluate(LPOptimumPolicy(cfg), env=env, dates=val_dates)["net_cost_eur"].mean())
    fig = plot_curves(curves, sc30, lp30, FIG_DIR / "ppo_ent_coef_curves.png")
    print(
        f"\nSaved {TABLE_DIR / f'ppo_ent_coef_{split}.csv'}, {TABLE_DIR / f'ppo_ent_coef_{split}_runs.csv'} and {fig}"
    )


if __name__ == "__main__":
    main()
