"""Evaluate a policy (or the LP optimum) on every day of a split.

Every strategy starts each day with the same SoC and the same seed, so the numbers are directly
comparable. Policies follow the viewer interface (``reset(env, seed)``, ``act(obs, env) -> int``);
a policy with ``act_kwh(obs, env) -> float`` (the LP) is replayed with continuous energies through
``env.step_energy``, i.e. through the same physics and prices.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd

from flexpilot.agents.q_learning import QLearningAgent
from flexpilot.app_support import SB3Policy
from flexpilot.baselines.lp_optimum import LPOptimumPolicy
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.splits import Split, load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flows import energy_flows

COLUMNS = [
    "date",
    "cost_eur",
    "net_cost_eur",
    "wear_eur",
    "terminal_correction_eur",
    "import_kwh",
    "export_kwh",
    "battery_throughput_kwh",
    "equivalent_full_cycles",
    "share_import_negative_price",
    # Sanity checks.
    "end_soc",
    "battery_export_kwh",
    "grid_charge_last_hour_kwh",
]
N_VAL_DAYS = 30  # fixed val days for learning curves / EvalCallback (Q-learning and PPO)


def fixed_val_days(env: FlexHomeEnv, n: int = N_VAL_DAYS) -> list[dt.date]:
    """n days spread evenly over the env's split (every k-th day), always the same list."""
    step = max(len(env.days) // n, 1)
    return env.days[::step][:n]


def as_policy(policy_or_lp: Any, cfg: HouseholdConfig) -> Any:
    """Turn the accepted shorthands into an object with the policy interface.

    "lp" -> LP optimum; a ``QLearningAgent`` -> greedy Q-table policy; a path to a ``.zip`` ->
    PPO model (Stable-Baselines3, CPU, deterministic); a loaded SB3 model (has ``predict``) ->
    deterministic policy. Anything else is returned unchanged.
    """
    if isinstance(policy_or_lp, Path) or (isinstance(policy_or_lp, str) and policy_or_lp.endswith(".zip")):
        return SB3Policy(Path(policy_or_lp), "PPO")
    if isinstance(policy_or_lp, str):
        if policy_or_lp.lower() != "lp":
            raise ValueError(f"Unknown policy {policy_or_lp!r}; pass a policy object, 'lp' or a .zip model path")
        return LPOptimumPolicy(cfg)
    if isinstance(policy_or_lp, QLearningAgent):
        return policy_or_lp.as_policy()  # greedy Q-table policy
    if hasattr(policy_or_lp, "predict") and not hasattr(policy_or_lp, "act"):
        return SB3Policy.from_model(policy_or_lp)  # loaded SB3 model
    return policy_or_lp


def run_episode(env: FlexHomeEnv, policy: Any, date: str, start_soc: float, seed: int = 0) -> pd.DataFrame:
    """Play one day with ``policy`` and return the env's episode history."""
    obs, _ = env.reset(seed=seed, options={"date": date, "soc": start_soc})
    if hasattr(policy, "reset"):
        policy.reset(env, seed)
    continuous = hasattr(policy, "act_kwh")
    done = False
    while not done:
        if continuous:
            obs, _, terminated, truncated, _ = env.step_energy(policy.act_kwh(obs, env))
        else:
            obs, _, terminated, truncated, _ = env.step(policy.act(obs, env))
        done = terminated or truncated
    return env.episode_history()


def day_metrics(hist: pd.DataFrame, capacity_kwh: float) -> dict[str, Any]:
    """One result row for a played day.

    cost_eur is the electricity bill; net_cost_eur = bill + wear - terminal correction (the
    negative episode return), which does not reward simply emptying the battery.
    Throughput is the stored-energy change |ΔE| summed over the day; equivalent full cycles
    (Vollzyklen) = throughput / (2 * capacity).
    """
    flows = pd.DataFrame(
        [
            energy_flows(p, ld, b)
            for p, ld, b in zip(hist["pv_kw"], hist["load_kw"], hist["battery_grid_kwh"], strict=True)
        ]
    )
    imp = float(hist["import_kwh"].sum())
    neg = float(hist.loc[hist["day_ahead_eur_kwh"] < 0, "import_kwh"].sum())
    throughput = float(hist["battery_kwh"].abs().sum())
    return {
        "date": hist["date"].iloc[0],
        "cost_eur": float(hist["cost_eur"].sum()),
        "net_cost_eur": float(-hist["reward"].sum()),
        "wear_eur": float(hist["wear_eur"].sum()),
        "terminal_correction_eur": float(hist["terminal_correction_eur"].sum()),
        "import_kwh": imp,
        "export_kwh": float(hist["export_kwh"].sum()),
        "battery_throughput_kwh": throughput,
        "equivalent_full_cycles": throughput / (2 * capacity_kwh),
        "share_import_negative_price": neg / imp if imp > 0 else 0.0,
        "end_soc": float(hist["soc"].iloc[-1]),
        "battery_export_kwh": float(flows["battery_grid"].sum()),
        "grid_charge_last_hour_kwh": float(flows["grid_battery"].iloc[-1]),
    }


def evaluate(
    policy_or_lp: Any,
    split: Split = "val",
    n_days: int | None = None,
    start_soc: float = 0.5,
    *,
    data: pd.DataFrame | None = None,
    config: HouseholdConfig | None = None,
    env: FlexHomeEnv | None = None,
    seed: int = 0,
    dates: list[dt.date] | None = None,
) -> pd.DataFrame:
    """One row per day of ``split`` (first ``n_days`` days, or exactly ``dates``, if given) with the COLUMNS metrics.

    ``policy_or_lp`` is a policy object, a ``QLearningAgent`` (played greedily), a PPO model
    (path to a ``.zip`` such as results/models/ppo_seed42/best_model.zip, or a loaded SB3 model;
    played deterministically) or the string "lp" for the perfect-foresight optimum.
    """
    cfg = config or (env.cfg if env is not None else load_config())
    if env is None:
        env = FlexHomeEnv(data=data if data is not None else load_hourly(), split=split, config=cfg)
    policy_or_lp = as_policy(policy_or_lp, cfg)
    days = list(dates) if dates is not None else (env.days if n_days is None else env.days[:n_days])
    rows = [
        day_metrics(run_episode(env, policy_or_lp, d.isoformat(), start_soc, seed), cfg.battery.capacity_kwh)
        for d in days
    ]
    return pd.DataFrame(rows, columns=COLUMNS)
