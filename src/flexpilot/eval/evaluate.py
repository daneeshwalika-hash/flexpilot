"""Evaluate a policy (or the LP optimum) on every day of a split.

Every strategy starts each day with the same SoC and the same seed, so the numbers are directly
comparable. Policies follow the viewer interface (``reset(env, seed)``, ``act(obs, env) -> int``);
a policy with ``act_kwh(obs, env) -> float`` (the LP) is replayed with continuous energies through
``env.step_energy``, i.e. through the same physics and prices.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from flexpilot import brain
from flexpilot.agents.q_learning import QLearningAgent
from flexpilot.app_support import SB3Policy
from flexpilot.baselines.lp_optimum import LPOptimumPolicy
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.splits import Split, load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flows import FLOW_EPS_KWH, energy_flows
from flexpilot.env.prices import WINDOWS, window_index

# §14a Modul 3 window labels as used in the docs (Niedertarif / Standardtarif / Hochtarif).
WINDOW_LABELS: dict[str, str] = {"low": "NT", "standard": "ST", "high": "HT"}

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
EQUAL_TOL_EUR = 1e-6  # per-day differences up to this count as "equal" (same as scripts/evaluate_baselines.py)
EV_COLUMNS = [  # Layer B only
    "ev_charge_kwh",  # wallbox-side energy
    "ev_pv_kwh",
    "ev_grid_kwh",
    "ev_nt_kwh",  # charged in §14a NT hours
    "ev_trip_kwh",
    "ev_shortfall_kwh",
    "ev_departures",
    "ev_departures_below_target",
    "ev_shield_overrides",  # hours in which the EV safety shield forced FAST
]
N_VAL_DAYS = 30  # fixed val days for learning curves / EvalCallback (Q-learning and PPO)


def fixed_val_days(env: FlexHomeEnv, n: int = N_VAL_DAYS) -> list[dt.date]:
    """n days spread evenly over the env's split (every k-th day), always the same list."""
    step = max(len(env.days) // n, 1)
    return env.days[::step][:n]


def unseen_val_days(env: FlexHomeEnv, n: int = N_VAL_DAYS) -> list[dt.date]:
    """Days of the split NOT used by the EvalCallback (val: 91 - 30 = 61 days, "val_unseen")."""
    seen = set(fixed_val_days(env, n))
    return [d for d in env.days if d not in seen]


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
    options: dict[str, Any] = {"date": date, "soc": start_soc}
    if env.ev_enabled:
        options["ev_soc"] = env.nominal_ev_soc(dt.date.fromisoformat(date))  # Layer B: consistent EV start state
    obs, _ = env.reset(seed=seed, options=options)
    if hasattr(policy, "reset"):
        policy.reset(env, seed)
    continuous = hasattr(policy, "act_kwh")
    done = False
    while not done:
        if continuous:
            request = policy.act_kwh(obs, env)  # float (Layer A) or (battery, EV) kWh (Layer B)
            step = env.step_energy(*request) if isinstance(request, tuple) else env.step_energy(request)
            obs, _, terminated, truncated, _ = step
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
    row = {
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
    if "ev_charge_kwh" in hist:  # Layer B
        row.update(
            ev_charge_kwh=float(hist["ev_charge_kwh"].sum()),
            ev_pv_kwh=float(hist["ev_charge_pv_kwh"].sum()),
            ev_grid_kwh=float(hist["ev_charge_grid_kwh"].sum()),
            ev_nt_kwh=float(hist.loc[hist["ev_in_nt"], "ev_charge_kwh"].sum()),
            ev_trip_kwh=float(hist["ev_trip_kwh"].sum()),
            ev_shortfall_kwh=float(hist["ev_shortfall_kwh"].sum()),
            ev_departures=float(hist["ev_departures"].sum()),
            ev_departures_below_target=float((hist["ev_shortfall_kwh"] > FLOW_EPS_KWH).sum()),
            ev_shield_overrides=float(hist["shield_override"].sum()),
        )
    return row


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
    final: bool = False,
) -> pd.DataFrame:
    """One row per day of ``split`` (first ``n_days`` days, or exactly ``dates``, if given) with the COLUMNS metrics.

    ``policy_or_lp`` is a policy object, a ``QLearningAgent`` (played greedily), a PPO model
    (path to a ``.zip`` such as results/models/ppo_seed42/best_model.zip, or a loaded SB3 model;
    played deterministically) or the string "lp" for the perfect-foresight optimum.
    """
    cfg = config or (env.cfg if env is not None else load_config())
    if env is None:
        brain.require_final(split, final)
        env = FlexHomeEnv(data=data if data is not None else load_hourly(), split=split, config=cfg)
    brain.require_final(env.split, final)
    policy_or_lp = as_policy(policy_or_lp, cfg)
    days = list(dates) if dates is not None else (env.days if n_days is None else env.days[:n_days])
    rows = [
        day_metrics(run_episode(env, policy_or_lp, d.isoformat(), start_soc, seed), cfg.battery.capacity_kwh)
        for d in days
    ]
    return pd.DataFrame(rows, columns=COLUMNS + (EV_COLUMNS if env.ev_enabled else []))


def evaluate_with_hours(
    policy_or_lp: Any,
    env: FlexHomeEnv,
    start_soc: float = 0.5,
    seed: int = 0,
    dates: list[dt.date] | None = None,
    final: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Like ``evaluate`` (same days, SoC, seed), but also returns every played hour.

    Returns (per-day COLUMNS metrics, hourly env history of all days stacked).
    """
    brain.require_final(env.split, final)
    policy = as_policy(policy_or_lp, env.cfg)
    days = list(dates) if dates is not None else env.days
    hists = [run_episode(env, policy, d.isoformat(), start_soc, seed) for d in days]
    per_day = pd.DataFrame(
        [day_metrics(h, env.cfg.battery.capacity_kwh) for h in hists],
        columns=COLUMNS + (EV_COLUMNS if env.ev_enabled else []),
    )
    return per_day, pd.concat(hists, ignore_index=True)


def grid_battery_series(hourly: pd.DataFrame) -> pd.Series:
    """Energy (kWh) per played hour that flows from the grid INTO the battery (PV surplus and house load excluded).

    The single definition behind every "grid charging" number (tables, brain, histograms): ``energy_flows`` serves the house
    from PV first, the PV surplus then fills the battery, only the rest of the charge energy comes from the grid.
    """
    return pd.Series(
        [
            energy_flows(p, ld, b)["grid_battery"]
            for p, ld, b in zip(hourly["pv_kw"], hourly["load_kw"], hourly["battery_grid_kwh"], strict=True)
        ],
        index=hourly.index,
    )


def grid_charge_by_hour(hourly: pd.DataFrame) -> np.ndarray:
    """kWh/day per hour of day (24 values) from grid into battery; sums to ``grid_charge_kwh_day`` of the same hours."""
    by_hour = grid_battery_series(hourly).groupby(hourly["hour"]).sum().reindex(range(24), fill_value=0.0)
    return by_hour.to_numpy() / hourly["date"].nunique()


def grid_charge_stats(hourly: pd.DataFrame, cfg: HouseholdConfig) -> dict[str, float]:
    """Grid charging (Netzladung) of the battery, overall and per §14a window (NT / ST / HT).

    An hour counts as a grid-charge hour only if energy really flowed from the grid into the
    battery (grid -> battery > FLOW_EPS_KWH): a GRID mode clipped to zero at full SoC, or one
    that only stores PV surplus, does not count. For the discrete env modes this is exactly
    "GRID_HALF / GRID_FULL hours that charged from the grid".

    Returns grid_charge_kwh_day (grid -> battery energy per day), grid_charge_share_all and
    grid_charge_share_<NT|ST|HT> (share of all hours of that window), and hours_<NT|ST|HT>.
    """
    grid_kwh = grid_battery_series(hourly)
    charged = grid_kwh > FLOW_EPS_KWH
    months = pd.to_datetime(hourly["date"]).dt.month.to_numpy()
    window = pd.Series(
        [WINDOW_LABELS[WINDOWS[i]] for i in window_index(hourly["hour"].to_numpy(), months, cfg)],
        index=hourly.index,
    )
    out: dict[str, float] = {
        "grid_charge_kwh_day": float(grid_kwh.sum() / hourly["date"].nunique()),
        "grid_charge_share_all": float(charged.mean()),
    }
    for label in WINDOW_LABELS.values():
        in_window = window == label
        out[f"hours_{label}"] = float(in_window.sum())
        out[f"grid_charge_share_{label}"] = float(charged[in_window].mean()) if in_window.any() else float("nan")
    return out


def ev_metrics(per_day: pd.DataFrame) -> dict[str, float]:
    """Layer B EV metrics per day (empty in Layer A): charge kWh/day, PV and NT shares, shortfall, missed targets."""
    if "ev_charge_kwh" not in per_day:
        return {}
    charge = float(per_day["ev_charge_kwh"].sum())
    deps = float(per_day["ev_departures"].sum())
    return {
        "ev_charge_kwh_day": float(per_day["ev_charge_kwh"].mean()),
        "ev_trip_kwh_day": float(per_day["ev_trip_kwh"].mean()),
        "ev_grid_kwh_day": float(per_day["ev_grid_kwh"].mean()),
        "ev_pv_kwh_day": float(per_day["ev_pv_kwh"].mean()),
        "ev_pv_share": float(per_day["ev_pv_kwh"].sum()) / charge if charge > 0 else 0.0,
        "ev_nt_share": float(per_day["ev_nt_kwh"].sum()) / charge if charge > 0 else 0.0,
        "ev_shortfall_kwh_day": float(per_day["ev_shortfall_kwh"].mean()),
        "ev_departures_below_target": float(per_day["ev_departures_below_target"].sum()),
        "ev_departures": deps,
        "ev_shield_overrides_day": float(per_day["ev_shield_overrides"].mean()),
        "ev_below_target_pct": 100.0 * float(per_day["ev_departures_below_target"].sum()) / deps if deps > 0 else 0.0,
    }


def run_metrics(per_day: pd.DataFrame, hourly: pd.DataFrame, sc: pd.Series, lp_mean: float,
                cfg: HouseholdConfig) -> dict[str, float]:  # fmt: skip
    """One strategy run on the split: cost, gap, paired comparison vs SC, cycles, grid charging."""
    cost = per_day.set_index("date")["net_cost_eur"]
    diff = cost - sc.loc[cost.index]
    return {
        "net_cost_eur_day": cost.mean(),
        "optimality_gap": (cost.mean() - lp_mean) / (sc.mean() - lp_mean),
        "diff_vs_sc_eur_day": diff.mean(),
        "days_better": float((diff < -EQUAL_TOL_EUR).sum()),
        "days_worse": float((diff > EQUAL_TOL_EUR).sum()),
        "days_equal": float((diff.abs() <= EQUAL_TOL_EUR).sum()),
        "cycles_day": per_day["equivalent_full_cycles"].mean(),
        **grid_charge_stats(hourly, cfg),
        **ev_metrics(per_day),
    }


# ---------------------------------------------------------------------------------------
# Evaluation of a named strategy, recorded in the project brain (brain/runs.jsonl)
# ---------------------------------------------------------------------------------------
SC_NAME, LP_NAME = "SelfConsumption", "LP optimum"


# Strongest rule per layer: the optimality gap is (agent - LP) / (strongest rule - LP), so the rule has gap 1.00 and the LP 0.00.
# (Records written before 2026-11-27 used EV_Immediate in Layer B; brain.regap rescales them from the stored costs.)
EV_REFERENCE_NAME = "EV_SmartPV_dayplan"


def reference_name(env: FlexHomeEnv) -> str:
    """Strategy the optimality gap and the better/worse/equal counts refer to: SelfConsumption (A), EV_SmartPV_dayplan (B)."""
    return EV_REFERENCE_NAME if env.ev_enabled else SC_NAME


def _references(env: FlexHomeEnv, start_soc: float) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Reference strategy and LP per-day / hourly results on all days of ``env`` (cached on the env)."""
    from flexpilot.baselines.ev_rules import EVSmartPVDayPlanPolicy  # local: the rules import the env package
    from flexpilot.baselines.rules import SelfConsumptionPolicy

    cache: dict[Any, Any] = env.__dict__.setdefault("_brain_refs", {})
    if start_soc not in cache:
        ref = EVSmartPVDayPlanPolicy(env.cfg) if env.ev_enabled else SelfConsumptionPolicy(env.cfg)
        cache[start_soc] = {
            reference_name(env): evaluate_with_hours(ref, env, start_soc, final=True),
            LP_NAME: evaluate_with_hours(LPOptimumPolicy(env.cfg), env, start_soc, final=True),
        }
    return cache[start_soc]


def _subset_metrics(
    per_day: pd.DataFrame, hourly: pd.DataFrame, dates: set[str] | None, refs: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    cfg: HouseholdConfig,
) -> dict[str, float]:  # fmt: skip
    def sub(df: pd.DataFrame) -> pd.DataFrame:
        return df if dates is None else df[df["date"].isin(dates)]

    sc = sub(refs[next(k for k in refs if k != LP_NAME)][0]).set_index("date")["net_cost_eur"]
    lp_mean = float(sub(refs[LP_NAME][0])["net_cost_eur"].mean())
    return run_metrics(sub(per_day), sub(hourly), sc, lp_mean, cfg)


def evaluate_strategy(
    name: str,
    policies: Sequence[Any],
    env: FlexHomeEnv,
    start_soc: float = 0.5,
    *,
    seeds: Sequence[int | None] | None = None,
    script: str,
    config_path: Path | None = None,
    model_paths: list[str] | None = None,
    mlflow_run_id: str | None = None,
    note: str = "",
    final: bool = False,
    record: bool = True,
    runs_path: Path = brain.RUNS_PATH,
    per_day_out: list[pd.DataFrame] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate one strategy (one policy, or one policy per training seed) and record it in the brain.

    On the val split two results are produced from the SAME episodes: "val" (all days) and
    "val_unseen" (the days the EvalCallback did not use). Other splits give one result under their own
    name (the test split needs ``final=True``). Several seeds are aggregated as mean ± std (ddof=1) over
    the seeds, with the per-seed values kept. Returns {split label: record}; with ``record=True``
    each is appended to the registry and the leaderboard is refreshed.

    ``per_day_out``: if a list is given, one copy of the per-day COLUMNS table (all days of ``env``) is appended per
    policy, in the order of ``policies``. It only exposes what is computed anyway; results and records do not change.
    """
    brain.require_final(env.split, final)
    seed_list = list(seeds) if seeds is not None else [None] * len(policies)
    refs = _references(env, start_soc)
    unseen = {d.isoformat() for d in unseen_val_days(env)} if env.split == "val" else None
    views: dict[str, set[str] | None] = {env.split: None}
    if unseen is not None:
        views["val_unseen"] = unseen
    per_seed: dict[str, list[dict[str, Any]]] = {label: [] for label in views}
    for seed, policy in zip(seed_list, policies, strict=True):
        if name in refs:
            per_day, hourly = refs[name]
        else:
            per_day, hourly = evaluate_with_hours(policy, env, start_soc, final=final)
        if per_day_out is not None:
            per_day_out.append(per_day.copy())
        for label, dates in views.items():
            m = _subset_metrics(per_day, hourly, dates, refs, env.cfg)
            cost = per_day if dates is None else per_day[per_day["date"].isin(dates)]
            per_seed[label].append({"seed": seed, "cost_eur_day": m["net_cost_eur_day"], "opt_gap": m["optimality_gap"],
                                    "better": m["days_better"], "worse": m["days_worse"], "equal": m["days_equal"],
                                    "grid_charge_kwh_day": m["grid_charge_kwh_day"],
                                    "day_std": float(cost["net_cost_eur"].std()),
                                    **{k: v for k, v in m.items() if k.startswith("ev_")}})  # fmt: skip
    out: dict[str, dict[str, Any]] = {}
    for label, rows in per_seed.items():
        df = pd.DataFrame(rows)
        multi = len(df) > 1
        metrics = {"cost_eur_day_mean": float(df["cost_eur_day"].mean()),
                   "cost_eur_day_std": float(df["cost_eur_day"].std(ddof=1)) if multi else float(df["day_std"].iloc[0]),
                   "std_over": "seeds" if multi else "days",
                   "opt_gap": float(df["opt_gap"].mean()), "better": float(df["better"].mean()),
                   "worse": float(df["worse"].mean()), "equal": float(df["equal"].mean()),
                   "grid_charge_kwh_day": float(df["grid_charge_kwh_day"].mean())}  # fmt: skip
        for col in (c for c in df.columns if c.startswith("ev_")):
            metrics[col] = float(df[col].mean())
        metrics["reference"] = reference_name(env)
        if multi:
            metrics["opt_gap_std"] = float(df["opt_gap"].std(ddof=1))
            metrics["grid_charge_kwh_day_std"] = float(df["grid_charge_kwh_day"].std(ddof=1))
        n_days = len(env.days) if views[label] is None else len(views[label] or ())
        rec = {"strategy": name, "split": label, "n_days": n_days, "metrics": metrics, "per_seed": rows}
        if record:
            rec = brain.record_run(strategy=name, split=label, n_days=n_days, start_soc=start_soc, seeds=seed_list,
                                   metrics=metrics, per_seed=rows, script=script, config_path=config_path,
                                   model_path=model_paths, mlflow_run_id=mlflow_run_id, note=note, final=final,
                                   path=runs_path, layer="B" if env.ev_enabled else "A",
                                   design=brain.LAYER_DESIGN["B" if env.ev_enabled else "A"],
                                   tariff_version=env.cfg.tariff_version)  # fmt: skip
        out[label] = rec
    if record and runs_path == brain.RUNS_PATH:
        brain.render_leaderboard()
    return out
