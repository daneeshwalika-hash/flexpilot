"""Final, one-time evaluation on the test split (2026-01-01 .. last complete day in the data), Layers A and B.

Usage (from the project root, in WSL):
    uv run python scripts/final_test.py --dry-run [--scratch DIR]   # 3 validation days, records nothing
    uv run python scripts/final_test.py --final                     # the single test run

Fixed in advance (2026-12-19, before any test number was seen):
- split "test", tariff netzebw_2026_v2, forecast_noise 0.10 (from the configs), env reset seed 0, start SoC 0.5;
- strategies and models: the rules, the BC+PPO / PPO / DQN models of ``flexpilot.analysis.forecast_noise.LAYERS``
  (the same best_model.zip files as the reported val_unseen records), MPC_LP and the LP optimum; in Layer B the
  learned agents and MPC_LP run behind the EVSafetyShield;
- the strongest-rule reference ``brain.STRONGEST_RULE`` (A: SelfConsumption, B: EV_SmartPV_dayplan) for savings,
  optimality gap and the paired comparisons, even if another rule turns out cheaper on the test days.

``--final`` records every strategy through ``evaluate_strategy`` (split "test", final true) and refuses to run if the
working tree is dirty or if final test records already exist. ``--dry-run`` evaluates the first 3 validation days
(split "all" restricted to those days) with ``record=False`` and writes nothing to brain/ or results/; with
``--scratch DIR`` its report and figures go to DIR. Evaluation only: no training, no config change.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flexpilot import brain  # noqa: E402
from flexpilot.agents.shield import shielded  # noqa: E402
from flexpilot.analysis.forecast_noise import LAYERS, make_policy  # noqa: E402
from flexpilot.analysis.paired import PairedResult, paired_comparison  # noqa: E402
from flexpilot.baselines.ev_rules import EV_RULES, IDLE_EV_REFERENCE, idle_ev_reference  # noqa: E402
from flexpilot.baselines.lp_optimum import LPOptimumPolicy  # noqa: E402
from flexpilot.baselines.mpc import MPC_NAME, MPCPolicy  # noqa: E402
from flexpilot.baselines.rules import IdlePolicy, PriceThresholdPolicy, SelfConsumptionPolicy  # noqa: E402
from flexpilot.config import HouseholdConfig, load_config  # noqa: E402
from flexpilot.data.loaders import PROJECT_ROOT  # noqa: E402
from flexpilot.data.splits import load_hourly, split_days  # noqa: E402
from flexpilot.env import FlexHomeEnv  # noqa: E402
from flexpilot.eval.evaluate import LP_NAME, evaluate_strategy  # noqa: E402

SCRIPT = "scripts/final_test.py"
RESULTS = PROJECT_ROOT / "results"
OUT_MD = RESULTS / "final_test.md"
FIG_DIR = RESULTS / "figures"
START_SOC = 0.5
RESET_SEED = 0  # evaluate_strategy plays every day with env reset seed 0
DAYS_PER_YEAR = 365
DRY_RUN_DAYS = 3
EPS_EUR = 1e-6  # |rule| or |rule - LP| below this: savings % / optimality gap undefined ("n/a")
IDLE_A = "Idle (no battery)"
# Okabe-Ito identity colours (validated with the dataviz palette script); rules and LP are gray context.
FAMILY_COLORS = {"BC+PPO": "#009E73", "PPO": "#0072B2", "DQN": "#D55E00", "MPC": "#CC79A7",
                 "rule": "#A6A6A6", "LP": "#4D4D4D"}  # fmt: skip
FAMILY_LABELS = {"rule": "rule", "BC+PPO": "BC+PPO", "PPO": "PPO", "DQN": "DQN", "MPC": "MPC_LP (rolling LP)",
                 "LP": "LP optimum (perfect foresight)"}  # fmt: skip


@dataclass
class Entry:
    """One strategy of the final test: one policy, or one per training seed."""

    name: str
    family: str  # key of FAMILY_COLORS
    policies: list[Any]
    seeds: list[int | None]
    model_paths: list[str] | None = None
    model_sha: list[str] | None = None
    val_name: str | None = None  # name of the comparable val_unseen record (defaults to ``name``)
    per_day: list[pd.DataFrame] = field(default_factory=list)
    seconds: float = 0.0


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def rel(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def layer_config(layer: str) -> tuple[HouseholdConfig, Path]:
    path = PROJECT_ROOT / "configs" / LAYERS[layer].config
    return load_config(path), path


def build_entries(layer: str, cfg: HouseholdConfig) -> list[Entry]:
    """The fixed strategy list of a layer (rules, learned agents, MPC_LP, LP)."""
    spec = LAYERS[layer]
    if layer == "A":
        entries = [Entry(IDLE_A, "rule", [IdlePolicy(cfg)], [None]),
                   Entry("SelfConsumption", "rule", [SelfConsumptionPolicy(cfg)], [None]),
                   Entry("PriceThreshold", "rule", [PriceThresholdPolicy(cfg)], [None])]  # fmt: skip
    else:
        entries = [Entry(IDLE_EV_REFERENCE, "rule", [idle_ev_reference(cfg)], [None])]
        entries += [Entry(name, "rule", [cls(cfg)], [None]) for name, cls in EV_RULES.items()]
    for a in spec.agents:
        entries.append(Entry(a.name, a.short, [make_policy(a, p, cfg, spec.shield) for p in a.paths], list(a.seeds),
                             [rel(p) for p in a.paths], [sha12(p) for p in a.paths]))  # fmt: skip
    mpc = MPCPolicy(cfg)
    mpc_name = f"{MPC_NAME}+Shield" if spec.shield else MPC_NAME
    entries.append(Entry(mpc_name, "MPC", [shielded(mpc, cfg) if spec.shield else mpc], [None],
                         val_name=f"{mpc_name} [noise {cfg.forecast_noise:.2f}]"))  # fmt: skip
    entries.append(Entry(LP_NAME, "LP", [LPOptimumPolicy(cfg)], [None]))
    return entries


def make_env(data: pd.DataFrame, cfg: HouseholdConfig, dry_run: bool) -> FlexHomeEnv:
    """Test env; for the dry run an "all" env restricted to the first validation days (single view, no unseen subset)."""
    if not dry_run:
        return FlexHomeEnv(data=data, split="test", config=cfg)
    env = FlexHomeEnv(data=data, split="all", config=cfg)
    env.days = split_days(data, "val")[:DRY_RUN_DAYS]
    return env


def existing_final_records(layer: str) -> list[dict[str, Any]]:
    return [r for r in brain.load_runs() if r["split"] == "test" and r.get("final") and r.get("layer", "A") == layer]


# ---------------------------------------------------------------------------------------
# Summaries (pure functions on the per-day tables, tested in tests/test_final_test.py)
# ---------------------------------------------------------------------------------------
def day_costs(per_day: list[pd.DataFrame]) -> pd.Series:
    """Net cost per day, mean over the seeds (one table per seed)."""
    return pd.concat([d.set_index("date")["net_cost_eur"] for d in per_day], axis=1).mean(axis=1)


def summarise(entry: Entry, rule_cost: float, lp_cost: float) -> dict[str, Any]:
    """€/day (mean ± std over seeds), €/year, savings vs the strongest rule, gap, cycles and EV misses."""
    seed_means = np.array([d["net_cost_eur"].mean() for d in entry.per_day])
    cost = float(seed_means.mean())
    out: dict[str, Any] = {
        "name": entry.name,
        "family": entry.family,
        "eur_day": cost,
        "eur_day_std": float(seed_means.std(ddof=1)) if len(seed_means) > 1 else None,
        "eur_year": cost * DAYS_PER_YEAR,
        # / |rule|: the sign stays "positive = cheaper than the rule" also when net costs are negative (feed-in income)
        "savings_pct": 100.0 * (rule_cost - cost) / abs(rule_cost) if abs(rule_cost) > EPS_EUR else float("nan"),
        "savings_eur_year": (rule_cost - cost) * DAYS_PER_YEAR,
        "opt_gap": brain.optimality_gap(cost, lp_cost, rule_cost)
        if abs(rule_cost - lp_cost) > EPS_EUR
        else float("nan"),
        "cycles_day": float(np.mean([d["equivalent_full_cycles"].mean() for d in entry.per_day])),
        "n_seeds": len(seed_means),
        "seconds": entry.seconds,
    }
    if "ev_departures_below_target" in entry.per_day[0]:
        out["misses"] = float(np.mean([d["ev_departures_below_target"].sum() for d in entry.per_day]))
        out["departures"] = float(np.mean([d["ev_departures"].sum() for d in entry.per_day]))
        out["shield_hours"] = float(np.mean([d["ev_shield_overrides"].sum() for d in entry.per_day]))
    return out


def val_unseen_costs(layer: str, entries: list[Entry]) -> dict[str, float]:
    """Reported val_unseen €/day per strategy (leaderboard records; MPC_LP: its noise-0.10 record, mean of 5 noise seeds)."""
    best = {r["strategy"]: r["metrics"]["cost_eur_day_mean"] for r in brain.best_runs("val_unseen", layer=layer)}
    latest: dict[str, float] = {}
    tariff = brain.current_tariff()
    for r in brain.load_runs():
        if r["split"] == "val_unseen" and r.get("layer", "A") == layer and r.get("tariff_version") == tariff:
            latest[r["strategy"]] = r["metrics"]["cost_eur_day_mean"]
    out: dict[str, float] = {}
    for e in entries:
        key = e.val_name or e.name
        if key in best or key in latest:
            out[e.name] = best.get(key, latest.get(key, float("nan")))
    return out


def fmt_num(x: float, fmt: str, suffix: str = "") -> str:
    """Number with ``fmt``, or "n/a" if it is undefined (nan)."""
    return f"{x:{fmt}}{suffix}" if np.isfinite(x) else "n/a"


def fmt_paired(r: PairedResult) -> str:
    return (f"{r.mean_diff:+.3f} | [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.better} / {r.worse} / {r.equal} | "
            f"{'yes' if r.significant else 'no'}")  # fmt: skip


def layer_table(rows: list[dict[str, Any]], rule: str, val: dict[str, float], ev: bool) -> str:
    head = ("| Strategy | Seeds | €/day (± over seeds) | €/year | Savings vs " + rule + " | Savings €/year | Opt. gap ("
            + rule + "=1) | Full cycles/day |" + (" EV misses / departures | Shield hours |" if ev else "")
            + " val_unseen61 €/day | Test - val €/day |")  # fmt: skip
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in sorted(rows, key=lambda x: x["eur_day"]):
        cost = f"{r['eur_day']:.3f}" + (f" ± {r['eur_day_std']:.3f}" if r["eur_day_std"] is not None else "")
        v = val.get(r["name"])
        vtxt = (f"{v:.3f} | {r['eur_day'] - v:+.3f}") if v is not None and np.isfinite(v) else "- | -"
        ev_txt = f" {r['misses']:.1f} / {r['departures']:.0f} | {r['shield_hours']:.1f} |" if ev else ""
        lines.append(f"| {r['name']} | {r['n_seeds']} | {cost} | {r['eur_year']:.0f} | {fmt_num(r['savings_pct'], '+.1f', ' %')} | "
                     f"{r['savings_eur_year']:+.0f} | {fmt_num(r['opt_gap'], '.2f')} | {r['cycles_day']:.2f} |{ev_txt} {vtxt} |")  # fmt: skip
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------
def x_range(values: list[float]) -> tuple[float, float, float]:
    """(left, right, label x) of a bar axis that always contains 0 and every value, with room for value labels."""
    finite = [v for v in values if np.isfinite(v)] + [0.0]
    lo, hi = min(finite), max(finite)
    span = (hi - lo) or 1.0
    return (lo - 0.04 * span if lo < 0 else 0.0), hi + 0.17 * span, hi + 0.03 * span


def cost_figure(
    layer: str, rows: list[dict[str, Any]], val: dict[str, float], n_days: int, label: str, stem: Path
) -> None:
    rows = sorted(rows, key=lambda x: x["eur_day"], reverse=True)  # cheapest at the top
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.8))
    y = np.arange(len(rows))
    colors = [FAMILY_COLORS[r["family"]] for r in rows]
    std = [r["eur_day_std"] or 0.0 for r in rows]
    cost = [r["eur_day"] for r in rows]
    ax.barh(y, cost, height=0.62, color=colors, xerr=std, error_kw={"ecolor": "#222222", "elinewidth": 1, "capsize": 3})
    vx = [val.get(r["name"], np.nan) for r in rows]
    ax.scatter(vx, y, s=46, facecolors="white", edgecolors="#222222", linewidths=1.4, zorder=3)
    left, right, text_x = x_range([c - s for c, s in zip(cost, std, strict=True)]
                                  + [c + s for c, s in zip(cost, std, strict=True)] + vx)  # fmt: skip
    for yi, c in zip(y, cost, strict=True):
        ax.text(text_x, yi, f"{c:.3f}", va="center", ha="left", fontsize=8.5, color="#222222")
    if left < 0:
        ax.axvline(0, color="#222222", lw=0.8)
    ax.set_yticks(y, [r["name"] for r in rows], fontsize=8.5)
    ax.set_xlim(left, right)
    ax.set_xlabel(f"net cost €/day ({label}, {n_days} days; lower is better)")
    ax.set_title(f"Layer {layer}: final test, net cost per strategy", fontsize=11, loc="left")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    used = [f for f in FAMILY_COLORS if any(r["family"] == f for r in rows)]  # fixed legend order
    handles: list[Any] = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[f]) for f in used]
    handles.append(plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#222222"))
    ax.legend(handles, [FAMILY_LABELS[f] for f in used] + ["val_unseen61 (reported)"], frameon=False, fontsize=8,
              loc="upper center", bbox_to_anchor=(0.4, -0.48 / (0.42 * len(rows) + 0.9)), ncol=4)  # fmt: skip
    save(fig, stem)


def paired_figure(pairs: list[tuple[str, PairedResult]], label: str, stem: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(pairs) + 1.5))
    y = np.arange(len(pairs))[::-1]
    for yi, (_name, r) in zip(y, pairs, strict=True):
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color="#222222", lw=2)
        ax.scatter([r.mean_diff], [yi], s=60, color="#222222", zorder=3)
        ax.text(1.02, yi, f"{r.mean_diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]", fontsize=8, va="center",
                transform=ax.get_yaxis_transform())  # fmt: skip
    ax.text(1.02, len(pairs) - 0.45, "mean [95 % CI]", fontsize=8, va="center", color="#555555",
            transform=ax.get_yaxis_transform())  # fmt: skip
    ax.axvline(0, color="#888888", lw=1, ls="--")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
    ax.set_yticks(y, [n for n, _ in pairs], fontsize=8.5)
    ax.set_ylim(-0.6, len(pairs) - 0.2)
    ax.set_xlabel(f"per-day difference €/day, first - second ({label}); < 0: first is cheaper")
    ax.set_title("Paired per-day differences, 95 % bootstrap CI", fontsize=11, loc="left")
    ax.grid(axis="x", alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, stem)


def save(fig: Any, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=150, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------
def run_layer(layer: str, data: pd.DataFrame, dry_run: bool) -> dict[str, Any]:
    cfg, cfg_path = layer_config(layer)
    env = make_env(data, cfg, dry_run)
    entries = build_entries(layer, cfg)
    note = (f"FINAL test: run once, fixed protocol (reset seed {RESET_SEED}, forecast_noise {cfg.forecast_noise}, "
            f"start SoC {START_SOC}, reference {brain.STRONGEST_RULE[layer]} fixed in advance)")  # fmt: skip
    for e in entries:
        start = time.perf_counter()
        sha = f"; model sha256[:12] {', '.join(e.model_sha)}" if e.model_sha else ""
        evaluate_strategy(e.name, e.policies, env, START_SOC, seeds=e.seeds, script=SCRIPT, config_path=cfg_path,
                          model_paths=e.model_paths, note=note + sha, final=not dry_run, record=not dry_run,
                          per_day_out=e.per_day)  # fmt: skip
        e.seconds = time.perf_counter() - start
        costs = [d["net_cost_eur"].mean() for d in e.per_day]
        print(
            f"Layer {layer} | {e.name}: {np.mean(costs):.3f} €/day ({len(costs)} pass(es), {e.seconds:.1f} s)",
            flush=True,
        )
    return {"layer": layer, "cfg": cfg, "env": env, "entries": entries}


def report(
    res: dict[str, Any], label: str
) -> tuple[str, list[dict[str, Any]], dict[str, float], list[tuple[str, PairedResult]]]:
    layer, entries, env = res["layer"], res["entries"], res["env"]
    by = {e.name: e for e in entries}
    rule = brain.STRONGEST_RULE[layer]
    rule_day, lp_day = day_costs(by[rule].per_day), day_costs(by[LP_NAME].per_day)
    rule_cost, lp_cost = float(rule_day.mean()), float(lp_day.mean())
    rows = [summarise(e, rule_cost, lp_cost) for e in entries]
    val = val_unseen_costs(layer, entries)
    bc = next(e for e in entries if e.family == "BC+PPO")
    mpc = next(e for e in entries if e.family == "MPC")
    bc_day, mpc_day = day_costs(bc.per_day), day_costs(mpc.per_day)
    pairs = [(f"{bc.name} - {rule}", paired_comparison(bc_day.to_numpy(), rule_day.loc[bc_day.index].to_numpy())),
             (f"{mpc.name} - {bc.name}", paired_comparison(mpc_day.to_numpy(), bc_day.loc[mpc_day.index].to_numpy()))]  # fmt: skip
    cheapest_rule = min((r for r in rows if r["family"] == "rule"), key=lambda r: r["eur_day"])
    ph = ("| Comparison (first - second) | Mean diff €/day | 95 % CI | Better / worse / equal days | CI excludes 0 |\n"
          "|---|---|---|---|---|")  # fmt: skip
    text = (f"## Layer {layer} ({env.days[0]} .. {env.days[-1]}, {len(env.days)} days, {label})\n\n"
            + layer_table(rows, rule, val, layer == "B") + "\n\n"
            + f"Cheapest rule on these days: {cheapest_rule['name']} ({cheapest_rule['eur_day']:.3f} €/day); "
            + f"reference stays {rule} (fixed in advance).\n\n"
            + f"**Paired per-day differences ({len(env.days)} days, per-day mean over model seeds, 10,000 bootstrap resamples)**\n\n"
            + ph + "\n" + "\n".join(f"| {n} | {fmt_paired(r)} |" for n, r in pairs) + "\n")  # fmt: skip
    return text, rows, val, pairs


def header(results: list[dict[str, Any]], dry_run: bool) -> str:
    commit, dirty = brain.git_state()
    models = "\n".join(f"- Layer {r['layer']} {e.name}: " + ", ".join(f"`{p}` ({s})" for p, s in zip(e.model_paths or [], e.model_sha or [], strict=True))
                       for r in results for e in r["entries"] if e.model_paths)  # fmt: skip
    kind = ("DRY RUN on the first 3 validation days - not a result, nothing recorded" if dry_run
            else "single final evaluation on the test split, recorded in brain/runs.jsonl with split=test, final=true")  # fmt: skip
    return (
        f"# FlexPilot final test ({kind})\n\n"
        f"Generated by `{SCRIPT}` at commit {commit}{' (dirty)' if dirty else ''}.\n\n"
        "## Protocol (fixed before the run)\n\n"
        "- Split test = 2026-01-01 .. last complete day in the data; DST days (23 h / 25 h) are skipped.\n"
        "- Tariff netzebw_2026_v2, forecast noise 0.10 on the future PV/load in the observation, env reset seed 0, "
        "start SoC 0.5; one pass per strategy and model seed. No tuning, retraining or config change.\n"
        "- Learned agents: the same best_model.zip files as the reported val_unseen records (3 training seeds each); "
        "Layer B agents and MPC_LP run behind the EVSafetyShield.\n"
        "- **MPC_LP used reset seed 0 only** (one noise draw); on validation it was averaged over 5 noise seeds (0-4).\n"
        "- **The strongest-rule reference was fixed in advance**: SelfConsumption (Layer A), EV_SmartPV_dayplan "
        "(Layer B). Savings %, optimality gap (rule = 1, LP = 0) and the paired comparisons use it.\n"
        "- Savings % = (rule - strategy) / |rule| × 100, positive = cheaper than the rule (also when net costs are "
        "negative through feed-in income); Savings €/year = (rule - strategy) × 365. n/a if undefined.\n"
        "- €/year = €/day × 365. Full cycles = battery throughput / (2 × capacity) per day (equivalent full cycles, "
        "Vollzyklen). EV misses = departures below the target SoC. Paired CIs: per-day differences, "
        "percentile bootstrap (flexpilot.analysis.paired, seed 0); days are autocorrelated, so the CIs are optimistic.\n"
        "- Last day in the data: the price look-ahead past midnight is padded with the last known value (env design).\n\n"
        f"Models (sha256 prefix):\n\n{models}\n\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--final", action="store_true", help="the single evaluation on the test split (records)")
    mode.add_argument("--dry-run", action="store_true", help="3 validation days, records and writes nothing")
    ap.add_argument("--scratch", type=Path, help="dry run only: write the report and figures to this folder")
    args = ap.parse_args()
    if args.final:
        if args.scratch:
            ap.error("--scratch is only for --dry-run")
        commit, dirty = brain.git_state()
        if dirty:
            sys.exit(
                "Refusing --final: the working tree is dirty (commit first so the records point to a clean commit)."
            )
        done = existing_final_records("A") + existing_final_records("B")
        if done:
            sys.exit(
                f"Refusing --final: {len(done)} final test records already exist; the test split is evaluated once."
            )
        print(f"FINAL test run at commit {commit}", flush=True)
    data = load_hourly()
    results = [run_layer(layer, data, args.dry_run) for layer in ("A", "B")]
    label = "dry run, 3 val days" if args.dry_run else "test 2026"
    parts, figs = [], []
    for res in results:
        text, rows, val, pairs = report(res, label)
        parts.append(text)
        figs.append((res, rows, val, pairs))
    md = header(results, args.dry_run) + "\n".join(parts)
    out_dir = None if args.dry_run and args.scratch is None else (args.scratch if args.dry_run else RESULTS)
    if out_dir is None:
        print("\n" + md)
        return
    fig_dir = out_dir if args.dry_run else FIG_DIR
    md_path = out_dir / ("final_test_dry_run.md" if args.dry_run else OUT_MD.name)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md, encoding="utf-8")
    all_pairs: list[tuple[str, PairedResult]] = []
    for res, rows, val, pairs in figs:
        cost_figure(
            res["layer"], rows, val, len(res["env"].days), label, fig_dir / f"final_test_layer_{res['layer'].lower()}"
        )
        all_pairs += [(f"Layer {res['layer']}: {n}", r) for n, r in pairs]
    paired_figure(all_pairs, label, fig_dir / "final_test_paired")
    print("\n" + md)
    print(f"Wrote {md_path} and figures in {fig_dir}")


if __name__ == "__main__":
    main()
