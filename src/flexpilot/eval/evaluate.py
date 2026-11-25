"""Evaluate a policy (or the LP optimum) on every day of a split.

Every strategy starts each day with the same SoC and the same seed, so the numbers are directly
comparable. Policies follow the viewer interface (``reset(env, seed)``, ``act(obs, env) -> int``);
a policy with ``act_kwh(obs, env) -> float`` (the LP) is replayed with continuous energies through
``env.step_energy``, i.e. through the same physics and prices.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from flexpilot.agents.q_learning import QLearningAgent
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
) -> pd.DataFrame:
    """One row per day of ``split`` (first ``n_days`` days if given) with the COLUMNS metrics.

    ``policy_or_lp`` is a policy object, a ``QLearningAgent`` (played greedily) or the string
    "lp" for the perfect-foresight optimum.
    """
    cfg = config or (env.cfg if env is not None else load_config())
    if env is None:
        env = FlexHomeEnv(data=data if data is not None else load_hourly(), split=split, config=cfg)
    if isinstance(policy_or_lp, str):
        if policy_or_lp.lower() != "lp":
            raise ValueError(f"Unknown policy {policy_or_lp!r}; pass a policy object or 'lp'")
        policy_or_lp = LPOptimumPolicy(cfg)
    elif isinstance(policy_or_lp, QLearningAgent):
        policy_or_lp = policy_or_lp.as_policy()  # greedy Q-table policy
    days = env.days if n_days is None else env.days[:n_days]
    rows = [
        day_metrics(run_episode(env, policy_or_lp, d.isoformat(), start_soc, seed), cfg.battery.capacity_kwh)
        for d in days
    ]
    return pd.DataFrame(rows, columns=COLUMNS)
