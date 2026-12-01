"""Forecast-noise robustness (Prognosefehler) of the trained agents, evaluation only.

The env adds multiplicative Gaussian noise (std = ``cfg.forecast_noise``) to the FUTURE PV and load values in the
observation (not "now", never to prices). Here the trained agents are played on val_unseen61 with noise 0 / 10 / 25 %.
Per noise level > 0 five noise seeds (the env reset seed, 0-4) are averaged per day. Rules read only measured values and
exact day-ahead prices (``env.current_inputs`` / ``day_inputs``), never the noisy observation, so they are identical at
every noise level. The LP stays at perfect foresight (reference line).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flexpilot.agents.dqn import DQNPolicy  # noqa: E402
from flexpilot.agents.shield import shielded  # noqa: E402
from flexpilot.analysis.paired import PairedResult, paired_comparison  # noqa: E402
from flexpilot.app_support import SB3Policy  # noqa: E402
from flexpilot.baselines.ev_rules import EVSmartPVDayPlanPolicy  # noqa: E402
from flexpilot.baselines.lp_optimum import LPOptimumPolicy  # noqa: E402
from flexpilot.baselines.rules import PriceThresholdPolicy, SelfConsumptionPolicy  # noqa: E402
from flexpilot.config import HouseholdConfig, load_config  # noqa: E402
from flexpilot.data.loaders import PROJECT_ROOT  # noqa: E402
from flexpilot.data.splits import load_hourly  # noqa: E402
from flexpilot.env import FlexHomeEnv  # noqa: E402
from flexpilot.eval.evaluate import evaluate_with_hours, unseen_val_days  # noqa: E402

MODELS = PROJECT_ROOT / "results" / "models"
NOISE_LEVELS = (0.0, 0.10, 0.25)
NOISE_SEEDS = (0, 1, 2, 3, 4)
START_SOC = 0.5
TRAIN_NOISE = 0.10  # household_default.yaml forecast_noise, used by every training run (no override anywhere)
COLORS = {"BC+PPO": "#009E73", "PPO": "#0072B2", "DQN": "#D55E00"}  # Okabe-Ito (colour-blind safe)


@dataclass(frozen=True)
class AgentSpec:
    name: str  # table / brain name
    short: str  # key into COLORS
    paths: tuple[Path, ...]
    seeds: tuple[int, ...]
    dqn: bool = False


@dataclass(frozen=True)
class LayerSpec:
    layer: str
    config: str
    shield: bool
    agents: tuple[AgentSpec, ...]
    rules: tuple[str, ...]  # rule names; the first one is the strongest rule (reference)


def _paths(folder: str, run: str, seeds: Sequence[int]) -> tuple[Path, ...]:
    return tuple(MODELS / folder / run.format(seed=s) / "best_model.zip" for s in seeds)


LAYERS: dict[str, LayerSpec] = {
    "A": LayerSpec("A", "household_default.yaml", False, (
        AgentSpec("BC+PPO (150 ep)", "BC+PPO", _paths("bc_ppo_e150", "bc_ppo_seed{seed}", (0, 1, 2)), (0, 1, 2)),
        AgentSpec("PPO 500k ent_coef=0", "PPO", _paths("", "ppo_ent0.0_seed{seed}", (42, 43, 44)), (42, 43, 44)),
        AgentSpec("DQN 500k", "DQN", _paths("dqn_layer_a", "dqn_layer_a_seed{seed}", (0, 1, 2)), (0, 1, 2), True),
    ), ("SelfConsumption", "PriceThreshold")),
    "B": LayerSpec("B", "household_layer_b.yaml", True, (
        AgentSpec("BC+PPO (Layer B)+Shield", "BC+PPO", _paths("bc_ppo_layer_b", "bc_ppo_seed{seed}", (0, 1, 2)), (0, 1, 2)),
        AgentSpec("PPO 500k (Layer B)+Shield", "PPO", _paths("layerb_ppo", "layerb_ppo_seed{seed}", (0, 1, 2)), (0, 1, 2)),
        AgentSpec("DQN 500k (Layer B)+Shield", "DQN", _paths("dqn_layer_b", "dqn_layer_b_seed{seed}", (0, 1, 2)), (0, 1, 2), True),
    ), ("EV_SmartPV_dayplan",)),
}  # fmt: skip


def noisy_env(data: pd.DataFrame, split: Any, cfg: HouseholdConfig, level: float) -> FlexHomeEnv:
    """Env with forecast noise ``level`` (the only config field that changes)."""
    return FlexHomeEnv(data=data, split=split, config=dataclasses.replace(cfg, forecast_noise=float(level)))


@dataclass
class DayResult:
    """Per-day net cost (mean over noise seeds) and missed EV departures (total over days, mean over noise seeds)."""

    cost: pd.Series
    misses: float


def play(policy: Any, env: FlexHomeEnv, dates: list[dt.date], noise_seeds: Sequence[int]) -> DayResult:
    """Play ``dates`` once per noise seed (env reset seed), average per day."""
    runs, misses = [], []
    for ns in noise_seeds:
        per_day, _ = evaluate_with_hours(policy, env, START_SOC, seed=ns, dates=dates)
        runs.append(per_day.set_index("date")["net_cost_eur"])
        misses.append(float(per_day["ev_departures_below_target"].sum()) if "ev_departures_below_target" in per_day else 0.0)
    return DayResult(pd.concat(runs, axis=1).mean(axis=1), float(np.mean(misses)))


def seeds_for(level: float) -> tuple[int, ...]:
    """Noise 0 is deterministic (no random draw in the observation): a single pass is enough."""
    return (0,) if level == 0 else NOISE_SEEDS


def optimality_gap(cost: float, lp_cost: float, rule_cost: float) -> float:
    """(agent - LP) / (strongest rule - LP), the same formula as ``flexpilot.brain.optimality_gap``."""
    return (cost - lp_cost) / (rule_cost - lp_cost)


def make_policy(spec: AgentSpec, path: Path, cfg: HouseholdConfig, shield: bool) -> Any:
    pol = DQNPolicy(path) if spec.dqn else SB3Policy(path, "PPO")
    return shielded(pol, cfg) if shield else pol


def make_rule(name: str, cfg: HouseholdConfig) -> Any:
    return {"SelfConsumption": SelfConsumptionPolicy, "PriceThreshold": PriceThresholdPolicy,
            "EV_SmartPV_dayplan": EVSmartPVDayPlanPolicy}[name](cfg)  # fmt: skip


@dataclass
class LayerResult:
    spec: LayerSpec
    dates: list[str]
    lp: pd.Series
    rules: dict[str, DayResult]
    agents: dict[tuple[str, float], list[DayResult]]  # (agent name, level) -> one DayResult per model seed

    def agent_day(self, name: str, level: float) -> pd.Series:
        """Per-day cost, mean over model seeds (and noise seeds)."""
        return pd.concat([r.cost for r in self.agents[(name, level)]], axis=1).mean(axis=1)

    def seed_costs(self, name: str, level: float) -> np.ndarray:
        return np.array([r.cost.mean() for r in self.agents[(name, level)]])

    def best_agent(self, level: float) -> str:
        return min((a.name for a in self.spec.agents), key=lambda n: float(self.seed_costs(n, level).mean()))


def run_layer(layer: str, levels: Sequence[float] = NOISE_LEVELS, progress: Callable[[str], None] = print) -> LayerResult:
    spec = LAYERS[layer]
    cfg = load_config(PROJECT_ROOT / "configs" / spec.config)
    data = load_hourly()
    base = noisy_env(data, "val", cfg, 0.0)
    dates = unseen_val_days(base)
    lp_pd, _ = evaluate_with_hours(LPOptimumPolicy(cfg), base, START_SOC, dates=dates)
    lp = lp_pd.set_index("date")["net_cost_eur"]
    rules = {r: play(make_rule(r, cfg), base, dates, (0,)) for r in spec.rules}
    agents: dict[tuple[str, float], list[DayResult]] = {}
    for level in levels:
        env = noisy_env(data, "val", cfg, level)
        for a in spec.agents:
            agents[(a.name, level)] = [play(make_policy(a, p, cfg, spec.shield), env, dates, seeds_for(level)) for p in a.paths]
            progress(f"{layer} noise {level:.2f} {a.name}: {np.mean([r.cost.mean() for r in agents[(a.name, level)]]):.3f}")
    return LayerResult(spec, [d.isoformat() for d in dates], lp, rules, agents)


def _pm(x: np.ndarray, fmt: str = ".3f") -> str:
    return f"{x.mean():{fmt}} ± {x.std(ddof=1):{fmt}}" if len(x) > 1 else f"{x.mean():{fmt}}"


def _paired(r: PairedResult) -> str:
    sig = "yes" if r.significant else "no"
    return f"{r.mean_diff:+.3f} | [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.better} / {r.worse} / {r.equal} | {sig}"


def tables(res: LayerResult, levels: Sequence[float] = NOISE_LEVELS) -> str:
    """Markdown: cost / misses / gap table plus both paired tables."""
    spec = res.spec
    ref = spec.rules[0]
    lp_mean = float(res.lp.mean())
    ref_mean = float(res.rules[ref].cost.mean())
    ev = spec.layer == "B"
    head = "| Strategy | Noise | Cost €/day (mean ± std over model seeds) | Opt. gap (" + ref + "=1) |" + (" EV misses (of 54) |" if ev else "")
    rows = [head, "|" + "---|" * (head.count("|") - 1)]
    for a in spec.agents:
        for lv in levels:
            c = res.seed_costs(a.name, lv)
            miss = _pm(np.array([r.misses for r in res.agents[(a.name, lv)]]), ".1f")
            rows.append(f"| {a.name} | {lv:.0%} | {_pm(c)} | {optimality_gap(float(c.mean()), lp_mean, ref_mean):.2f} |" + (f" {miss} |" if ev else ""))
    for r in spec.rules:
        c = float(res.rules[r].cost.mean())
        gap = optimality_gap(c, lp_mean, ref_mean)
        rows.append(f"| {r} (no forecast used) | all | {c:.3f} | {gap:.2f} |" + (f" {res.rules[r].misses:.1f} |" if ev else ""))
    rows.append(f"| LP optimum (perfect foresight) | all | {lp_mean:.3f} | 0.00 |" + (" 0.0 |" if ev else ""))
    ph = "| Comparison (agent - reference) | Mean diff €/day | 95 % CI | Better / worse / equal days | CI excludes 0 |\n|---|---|---|---|---|"
    pa = [ph]
    for a in spec.agents:
        for lv in levels[1:]:
            d = paired_comparison(res.agent_day(a.name, lv).to_numpy(), res.agent_day(a.name, levels[0]).to_numpy())
            pa.append(f"| {a.name}: {lv:.0%} vs 0 % | {_paired(d)} |")
    pb = [ph]
    for lv in levels:
        best = res.best_agent(lv)
        d = paired_comparison(res.agent_day(best, lv).to_numpy(), res.rules[ref].cost.reindex(res.dates).to_numpy())
        pb.append(f"| {best} vs {ref} at {lv:.0%} | {_paired(d)} |")
    return "\n".join(rows) + "\n\n**(a) Same agent, noise vs no noise**\n\n" + "\n".join(pa) + \
        "\n\n**(b) Best agent vs strongest rule**\n\n" + "\n".join(pb) + "\n"  # fmt: skip


def figure(res: LayerResult, out_stem: Path, levels: Sequence[float] = NOISE_LEVELS) -> None:
    """Cost vs noise level: agents with std-over-seeds error bars, strongest rule and LP as horizontal lines."""
    spec = res.spec
    fig, ax = plt.subplots(figsize=(7, 5.4))
    x = np.arange(len(levels))
    for i, a in enumerate(spec.agents):
        m = [float(res.seed_costs(a.name, lv).mean()) for lv in levels]
        s = [float(res.seed_costs(a.name, lv).std(ddof=1)) for lv in levels]
        ax.errorbar(x + (i - 1) * 0.04, m, yerr=s, color=COLORS[a.short], marker="o", lw=2, capsize=4, label=a.short + (" + Shield" if spec.shield else ""))
    ref = spec.rules[0]
    ax.axhline(float(res.rules[ref].cost.mean()), color="#555555", ls="--", lw=1.5, label=f"{ref} (rule, no forecast)")
    if len(spec.rules) > 1:
        ax.axhline(float(res.rules[spec.rules[1]].cost.mean()), color="#999999", ls=":", lw=1.5, label=f"{spec.rules[1]} (rule)")
    ax.axhline(float(res.lp.mean()), color="#000000", ls="-.", lw=1.2, label="LP optimum (perfect foresight)")
    ax.set_xticks(x, [f"{lv:.0%}" + (" (training)" if lv == TRAIN_NOISE else "") for lv in levels])
    ax.set_xlabel("forecast noise on future PV and load (std of multiplicative Gaussian)")
    ax.set_ylabel("net cost €/day (val_unseen, 61 days)")
    ax.set_title(f"Layer {spec.layer}: robustness to forecast errors")
    ax.grid(axis="y", alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=150)
    fig.savefig(out_stem.with_suffix(".svg"))
    plt.close(fig)
