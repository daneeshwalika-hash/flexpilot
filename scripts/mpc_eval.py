"""MPC baseline (rolling-horizon LP, noisy PV/load forecasts) vs BC+PPO, best rule and LP on val_unseen61 (tariff v2).

Usage: uv run python scripts/mpc_eval.py [--no-record]
Noise 0 / 0.10 / 0.25 on the future PV and load (levels > 0: noise seeds 0-4, mean per day), as in
scripts/forecast_noise_eval.py. Layer B: MPC_LP and BC+PPO behind the EVSafetyShield. Writes results/mpc_baseline.md and
results/figures/mpc_layer_{a,b}.png/.svg. Records "MPC_LP [noise x.xx]" (Layer B: "MPC_LP+Shield [noise x.xx]") with
the field noise_level, which keeps them off the BRAIN.md leaderboard. Evaluation only.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flexpilot import brain  # noqa: E402
from flexpilot.agents.shield import shielded  # noqa: E402
from flexpilot.analysis.forecast_noise import LAYERS, NOISE_LEVELS, make_policy, make_rule, noisy_env, seeds_for  # noqa: E402
from flexpilot.analysis.paired import PairedResult, paired_comparison  # noqa: E402
from flexpilot.baselines.lp_optimum import LPOptimumPolicy  # noqa: E402
from flexpilot.baselines.mpc import MPC_NAME, MPCPolicy  # noqa: E402
from flexpilot.config import load_config  # noqa: E402
from flexpilot.data.loaders import PROJECT_ROOT  # noqa: E402
from flexpilot.data.splits import load_hourly  # noqa: E402
from flexpilot.eval.evaluate import evaluate_with_hours, unseen_val_days  # noqa: E402

OUT = PROJECT_ROOT / "results" / "mpc_baseline.md"
FIG = PROJECT_ROOT / "results" / "figures"
SCRIPT = "scripts/mpc_eval.py"
COLORS = {"BC+PPO": "#009E73", MPC_NAME: "#CC79A7"}  # Okabe-Ito


@dataclass
class Runs:
    """One strategy at one noise level: per pass (noise seed or model seed) the per-day results and the wall time."""

    costs: list[pd.Series] = field(default_factory=list)  # per pass, indexed by date
    misses: list[float] = field(default_factory=list)  # missed departures per pass (sum over days)
    overrides: list[float] = field(default_factory=list)  # shield interventions per pass (sum over days)
    seconds: list[float] = field(default_factory=list)  # wall time per pass
    fallbacks: int = 0

    def add(self, policy: Any, env: Any, dates: list[Any], seed: int) -> None:
        start = time.perf_counter()
        per_day, _ = evaluate_with_hours(policy, env, 0.5, seed=seed, dates=dates)
        self.seconds.append(time.perf_counter() - start)
        self.costs.append(per_day.set_index("date")["net_cost_eur"])
        self.misses.append(float(per_day["ev_departures_below_target"].sum()) if "ev_departures_below_target" in per_day else 0.0)
        self.overrides.append(float(per_day["ev_shield_overrides"].sum()) if "ev_shield_overrides" in per_day else 0.0)

    def per_day(self) -> pd.Series:
        return pd.concat(self.costs, axis=1).mean(axis=1)

    def s_per_day(self) -> float:
        return float(np.sum(self.seconds) / sum(len(c) for c in self.costs))


def pm(x: list[float] | np.ndarray, fmt: str = ".3f") -> str:
    a = np.asarray(x, dtype=float)
    return f"{a.mean():{fmt}} ± {a.std(ddof=1):{fmt}}" if len(a) > 1 else f"{a.mean():{fmt}}"


def fmt_paired(r: PairedResult) -> str:
    return (f"{r.mean_diff:+.3f} | [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.better} / {r.worse} / {r.equal} | "
            f"{'yes' if r.significant else 'no'}")  # fmt: skip


def run_layer(layer: str) -> dict[str, Any]:
    spec = LAYERS[layer]
    cfg = load_config(PROJECT_ROOT / "configs" / spec.config)
    data = load_hourly()
    base = noisy_env(data, "val", cfg, 0.0)
    dates = unseen_val_days(base)
    lp, rule = Runs(), Runs()
    lp.add(LPOptimumPolicy(cfg), base, dates, 0)
    rule.add(make_rule(spec.rules[0], cfg), base, dates, 0)
    bc = spec.agents[0]  # BC+PPO (+Shield in Layer B)
    mpc: dict[float, Runs] = {}
    bcppo: dict[float, list[Runs]] = {}
    for level in NOISE_LEVELS:
        env = noisy_env(data, "val", cfg, level)
        mpc[level] = Runs()
        for ns in seeds_for(level):
            pol = MPCPolicy(cfg)
            mpc[level].add(shielded(pol, cfg) if spec.shield else pol, env, dates, ns)
            mpc[level].fallbacks += pol.fallbacks
            print(f"{layer} noise {level:.2f} seed {ns}: MPC {mpc[level].costs[-1].mean():.3f} €/day, "
                  f"{mpc[level].seconds[-1] / len(dates):.2f} s/day", flush=True)  # fmt: skip
        bcppo[level] = []
        for path in bc.paths:
            r = Runs()
            for ns in seeds_for(level):
                r.add(make_policy(bc, path, cfg, spec.shield), env, dates, ns)
            bcppo[level].append(r)
        print(f"{layer} noise {level:.2f}: BC+PPO {np.mean([r.per_day().mean() for r in bcppo[level]]):.3f} €/day", flush=True)
    return {"spec": spec, "cfg_path": PROJECT_ROOT / "configs" / spec.config, "dates": [d.isoformat() for d in dates],
            "lp": lp, "rule": rule, "mpc": mpc, "bcppo": bcppo, "bc_name": bc.name}  # fmt: skip


def mpc_name(layer: str, level: float) -> str:
    return f"{MPC_NAME}{'+Shield' if layer == 'B' else ''} [noise {level:.2f}]"


def report(res: dict[str, Any]) -> str:
    spec = res["spec"]
    ev = spec.layer == "B"
    lp_mean, rule_mean = float(res["lp"].per_day().mean()), float(res["rule"].per_day().mean())
    gap = lambda c: brain.optimality_gap(c, lp_mean, rule_mean)  # noqa: E731
    head = (f"| Strategy | Noise | Cost €/day | ± over | Opt. gap ({spec.rules[0]}=1) |"
            + (" EV misses (of 54) | Shield interventions (h, 61 days) |" if ev else "") + " Wall-clock s/day |")  # fmt: skip
    rows = [head, "|" + "---|" * (head.count("|") - 1)]
    for level in NOISE_LEVELS:
        m: Runs = res["mpc"][level]
        costs = [c.mean() for c in m.costs]
        rows.append(f"| {MPC_NAME}{' + Shield' if ev else ''} | {level:.0%} | {pm(costs)} | "
                    f"{'noise seeds (5)' if len(costs) > 1 else '-'} | {gap(float(np.mean(costs))):.2f} |"
                    + (f" {pm(m.misses, '.1f')} | {pm(m.overrides, '.1f')} |" if ev else "") + f" {m.s_per_day():.2f} |")  # fmt: skip
    for level in NOISE_LEVELS:
        b: list[Runs] = res["bcppo"][level]
        costs = [r.per_day().mean() for r in b]
        sec = float(np.mean([r.s_per_day() for r in b]))
        rows.append(f"| {res['bc_name']} | {level:.0%} | {pm(costs)} | model seeds (3) | {gap(float(np.mean(costs))):.2f} |"
                    + (f" {pm([np.mean(r.misses) for r in b], '.1f')} | {pm([np.mean(r.overrides) for r in b], '.1f')} |" if ev else "")
                    + f" {sec:.3f} |")  # fmt: skip
    r = res["rule"]
    rows.append(f"| {spec.rules[0]} (rule, no forecast) | all | {rule_mean:.3f} | - | 1.00 |"
                + (f" {r.misses[0]:.0f} | - |" if ev else "") + f" {r.s_per_day():.3f} |")  # fmt: skip
    rows.append(f"| LP optimum (perfect foresight) | - | {lp_mean:.3f} | - | 0.00 |" + (" 0 | - |" if ev else "")
                + f" {res['lp'].s_per_day():.3f} |")  # fmt: skip
    ph = "| Comparison (strategy - reference) | Mean diff €/day | 95 % CI | Better / worse / equal days | CI excludes 0 |\n|---|---|---|---|---|"
    pr = [ph]
    for level in NOISE_LEVELS:
        mpc_day = res["mpc"][level].per_day()
        bc_day = pd.concat([x.per_day() for x in res["bcppo"][level]], axis=1).mean(axis=1)
        rule_day = res["rule"].per_day()
        pr.append(f"| {MPC_NAME} vs {res['bc_name']} at {level:.0%} | {fmt_paired(paired_comparison(mpc_day.to_numpy(), bc_day.loc[mpc_day.index].to_numpy()))} |")
        pr.append(f"| {MPC_NAME} vs {spec.rules[0]} at {level:.0%} | {fmt_paired(paired_comparison(mpc_day.to_numpy(), rule_day.loc[mpc_day.index].to_numpy()))} |")
    fb = sum(res["mpc"][lv].fallbacks for lv in NOISE_LEVELS)
    return (f"## Layer {spec.layer}\n\n" + "\n".join(rows) + f"\n\nMPC solver fallbacks (no solution): {fb}.\n\n"
            "**Paired differences per day (61 days)**\n\n" + "\n".join(pr) + "\n")  # fmt: skip


def figure(res: dict[str, Any], stem: Path) -> None:
    spec = res["spec"]
    fig, ax = plt.subplots(figsize=(7, 5.4))
    x = np.arange(len(NOISE_LEVELS))
    sh = " + Shield" if spec.shield else ""
    bc = [[r.per_day().mean() for r in res["bcppo"][lv]] for lv in NOISE_LEVELS]
    mp = [[c.mean() for c in res["mpc"][lv].costs] for lv in NOISE_LEVELS]
    ax.errorbar(x - 0.03, [np.mean(v) for v in bc], yerr=[np.std(v, ddof=1) for v in bc], color=COLORS["BC+PPO"],
                marker="o", lw=2, capsize=4, label=f"BC+PPO{sh} (± model seeds)")  # fmt: skip
    ax.errorbar(x + 0.03, [np.mean(v) for v in mp], yerr=[np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in mp],
                color=COLORS[MPC_NAME], marker="s", lw=2, capsize=4, label=f"{MPC_NAME}{sh} (± noise seeds)")  # fmt: skip
    ax.axhline(float(res["rule"].per_day().mean()), color="#555555", ls="--", lw=1.5, label=f"{spec.rules[0]} (best rule)")
    ax.axhline(float(res["lp"].per_day().mean()), color="#000000", ls="-.", lw=1.2, label="LP optimum (perfect foresight)")
    ax.set_xticks(x, [f"{lv:.0%}" + (" (training)" if lv == 0.10 else "") for lv in NOISE_LEVELS])
    ax.set_xlabel("forecast noise on future PV and load (std of multiplicative Gaussian)")
    ax.set_ylabel("net cost €/day (val_unseen, 61 days)")
    ax.set_title(f"Layer {spec.layer}: MPC (rolling LP) vs BC+PPO")
    ax.grid(axis="y", alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=150)
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)


def record(res: dict[str, Any]) -> None:
    spec = res["spec"]
    lp_mean, rule_mean = float(res["lp"].per_day().mean()), float(res["rule"].per_day().mean())
    for level in NOISE_LEVELS:
        m: Runs = res["mpc"][level]
        costs = [float(c.mean()) for c in m.costs]
        seeds: list[int | None] = list(seeds_for(level))
        metrics = {"cost_eur_day_mean": float(np.mean(costs)),
                   "cost_eur_day_std": float(np.std(costs, ddof=1)) if len(costs) > 1 else float(m.costs[0].std()),
                   "std_over": "noise seeds" if len(costs) > 1 else "days",
                   "opt_gap": brain.optimality_gap(float(np.mean(costs)), lp_mean, rule_mean), "reference": spec.rules[0],
                   "noise_level": level, "seconds_per_day": m.s_per_day(), "solver_fallbacks": float(m.fallbacks),
                   "ev_departures_below_target": float(np.mean(m.misses)),
                   "ev_shield_overrides": float(np.mean(m.overrides))}  # fmt: skip
        per_seed = [{"seed": s, "cost_eur_day": c, "ev_departures_below_target": mi, "ev_shield_overrides": ov}
                    for s, c, mi, ov in zip(seeds, costs, m.misses, m.overrides, strict=True)]  # fmt: skip
        brain.record_run(strategy=mpc_name(spec.layer, level), split="val_unseen", n_days=len(res["dates"]), start_soc=0.5,
                         seeds=seeds, metrics=metrics, per_seed=per_seed, script=SCRIPT, config_path=res["cfg_path"],
                         layer=spec.layer, design=brain.LAYER_DESIGN[spec.layer], tariff_version="netzebw_2026_v2",
                         noise_level=level, note="MPC baseline: rolling-horizon LP, noisy PV/load forecasts, exact prices; "
                         "seeds = noise seeds (env reset seed); evaluation only")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args()
    parts = ["# MPC baseline: rolling-horizon LP with noisy forecasts (val_unseen61, tariff netzebw_2026_v2)\n",
             "Evaluation only. MPC_LP re-solves the LP of `lp_optimum.solve_day` every hour from the real current state "
             "(battery SoC; Layer B also EV SoC and availability) to the end of the day, with exact prices, the §14a tariff v2, "
             "the env's asymmetric terminal value (against the day's 00:00 energy, whole-day p_min / p_mean) and noisy PV/load "
             "forecasts (hours +1..+6 taken from the agents' observation, later hours drawn from the same noise model with the "
             "same reset seed); only the first hour is executed and mapped to the closest discrete action like the mode expert. "
             "Layer B: MPC_LP and BC+PPO run behind the EV safety shield. Levels > 0: 5 noise seeds, mean per day. "
             "± for MPC_LP is over noise seeds (it has no model seeds); ± for BC+PPO is over its 3 model seeds. "
             "Opt. gap = (cost - LP) / (best rule - LP) (`brain.optimality_gap`). Paired CI: per-day bootstrap, 10,000 resamples, "
             "seed 0; difference = strategy - reference (negative = strategy cheaper). Wall-clock seconds per day on this "
             "machine (CPU, one process), including model loading / LP building.\n"]  # fmt: skip
    results = [run_layer(layer) for layer in LAYERS]
    for res in results:
        figure(res, FIG / f"mpc_layer_{res['spec'].layer.lower()}")
        parts.append(report(res))
    OUT.write_text("\n".join(parts) + "\n@@INTERPRETATION@@\n")
    if not args.no_record:  # only after every report was built: runs.jsonl is append-only
        for res in results:
            record(res)
    print(OUT.read_text())


if __name__ == "__main__":
    main()
