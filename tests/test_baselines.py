"""Tests for the rule baselines, the LP optimum and the evaluation (sample / synthetic data)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from flexpilot.app_support import energy_flows
from flexpilot.baselines.lp_optimum import LPOptimumPolicy, solve_day, solve_env_day
from flexpilot.baselines.rules import IdlePolicy, PriceThresholdPolicy, SelfConsumptionPolicy
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import IDLE_ACTION
from flexpilot.eval.evaluate import COLUMNS, evaluate, run_episode

DAYS = ["2024-01-03", "2024-01-08", "2024-01-12"]
EPS = 1e-6


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_hourly(sample=True)


@pytest.fixture(scope="module")
def cfg() -> HouseholdConfig:
    return load_config()


@pytest.fixture()
def env(sample: pd.DataFrame, cfg: HouseholdConfig) -> FlexHomeEnv:
    return FlexHomeEnv(data=sample, split="train", config=cfg)


def flat_env(cfg: HouseholdConfig, pv: float = 0.0, load: float = 0.5) -> tuple[FlexHomeEnv, HouseholdConfig]:
    """Constant day-ahead price and the same §14a fee in every window: a flat buy price."""
    flat = {n: dataclasses.replace(getattr(cfg.grid_fee, n), eur_per_kwh=0.05) for n in ("low", "normal", "high")}
    flat_cfg = dataclasses.replace(cfg, grid_fee=dataclasses.replace(cfg.grid_fee, **flat))
    ts = pd.date_range("2024-01-08", periods=48, freq="h", tz="Europe/Berlin").tz_convert("UTC")
    data = pd.DataFrame({"ts_utc": ts, "ts_local": ts.tz_convert("Europe/Berlin"), "price_eur_kwh": 0.1,
                         "temp_c": 5.0, "pv_kw": pv, "load_kw": load})  # fmt: skip
    return FlexHomeEnv(data=data, split="all", config=flat_cfg), flat_cfg


@pytest.mark.parametrize("day", DAYS)
def test_lp_cost_not_above_any_rule(env: FlexHomeEnv, cfg: HouseholdConfig, day: str) -> None:
    rules = [IdlePolicy(cfg), SelfConsumptionPolicy(cfg), PriceThresholdPolicy(cfg)]
    rule_costs = [-run_episode(env, p, day, 0.5)["reward"].sum() for p in rules]
    env.reset(seed=0, options={"date": day, "soc": 0.5})
    lp = solve_env_day(env)
    assert lp.status == "Optimal"
    assert all(lp.objective_eur <= c + EPS for c in rule_costs)


@pytest.mark.parametrize("day", DAYS)
def test_lp_respects_limits_and_replays_exactly(env: FlexHomeEnv, cfg: HouseholdConfig, day: str) -> None:
    env.reset(seed=0, options={"date": day, "soc": 0.3})
    lp = solve_env_day(env)
    s, b = lp.schedule, cfg.battery
    assert len(s) == 24
    assert (s["soc"] >= b.soc_min - EPS).all() and (s["soc"] <= b.soc_max + EPS).all()
    assert (s["battery_grid_kwh"].abs() <= b.max_power_kw + EPS).all()
    assert (np.minimum(s["import_kwh"], s["export_kwh"]) <= EPS).all()
    # The same schedule played through the env gives the same costs and is never clipped.
    hist = run_episode(env, LPOptimumPolicy(cfg), day, 0.3)
    assert not hist["clipped"].any()
    assert hist["cost_eur"].sum() == pytest.approx(lp.cost_eur, abs=1e-6)
    assert -hist["reward"].sum() == pytest.approx(lp.objective_eur, abs=1e-6)
    np.testing.assert_allclose(hist["soc"], s["soc"], atol=1e-7)


def test_self_consumption_never_charges_from_grid(env: FlexHomeEnv, cfg: HouseholdConfig) -> None:
    policy = SelfConsumptionPolicy(cfg)
    charged = 0.0
    for day in [d.isoformat() for d in env.days]:
        hist = run_episode(env, policy, day, 0.2)
        for r in hist.to_dict("records"):
            assert energy_flows(r["pv_kw"], r["load_kw"], r["battery_grid_kwh"])["grid_battery"] == 0.0
            charged += max(r["battery_grid_kwh"], 0.0)
    assert charged > 0  # it does use PV surplus on some sample days


def test_self_consumption_levels(cfg: HouseholdConfig) -> None:
    policy = SelfConsumptionPolicy(cfg)
    cases = {(6.0, 0.5): 4, (3.0, 0.5): 3, (2.0, 0.5): IDLE_ACTION, (0.0, 4.0): 0, (0.0, 2.0): 1, (0.0, 1.0): IDLE_ACTION,
             (1.0, 1.0): IDLE_ACTION}  # fmt: skip
    for (pv, load), expected in cases.items():
        env, _ = flat_env(cfg, pv=pv, load=load)
        env.reset(seed=0, options={"date": "2024-01-08", "soc": 0.5})
        assert policy.act(None, env) == expected, (pv, load)


def test_price_threshold_flat_day_is_idle_and_not_better_than_lp(cfg: HouseholdConfig) -> None:
    env, flat_cfg = flat_env(cfg)
    hist = run_episode(env, PriceThresholdPolicy(flat_cfg), "2024-01-08", 0.5)
    assert (hist["battery_grid_kwh"] == 0).all()
    env.reset(seed=0, options={"date": "2024-01-08", "soc": 0.5})
    assert -hist["reward"].sum() >= solve_env_day(env).objective_eur - EPS


def test_price_threshold_charges_cheap_and_discharges_expensive(env: FlexHomeEnv, cfg: HouseholdConfig) -> None:
    hist = run_episode(env, PriceThresholdPolicy(cfg), DAYS[0], 0.5)
    lo, hi = np.quantile(hist["buy_price"], [0.25, 0.75])
    assert (hist.loc[(hist["buy_price"] > lo) & (hist["buy_price"] < hi), "request_kwh"] == 0).all()
    assert (hist.loc[hist["buy_price"] <= lo, "request_kwh"] == cfg.battery.max_power_kw).all()
    assert (hist.loc[hist["buy_price"] >= hi, "request_kwh"] == -cfg.battery.max_power_kw).all()


def test_lp_unbounded_trap_negative_prices(cfg: HouseholdConfig) -> None:
    """Buy price below feed-in: simultaneous import and export must not be possible."""
    env, flat_cfg = flat_env(cfg, pv=3.0, load=0.5)
    env.reset(seed=0, options={"date": "2024-01-08", "soc": 0.5})
    day = env.day_inputs()
    day["buy_price"] = -0.05
    lp = solve_day(day, flat_cfg, 0.5)
    assert (np.minimum(lp.schedule["import_kwh"], lp.schedule["export_kwh"]) <= EPS).all()
    assert np.isfinite(lp.objective_eur)


def test_evaluate_columns_and_same_start(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    res = evaluate(IdlePolicy(cfg), "train", n_days=3, data=sample, config=cfg)
    assert list(res.columns) == COLUMNS and len(res) == 3
    assert (res["equivalent_full_cycles"] == 0).all() and (res["terminal_correction_eur"] == 0).all()
    lp = evaluate("lp", "train", n_days=3, data=sample, config=cfg)
    assert (lp["net_cost_eur"] <= res["net_cost_eur"] + EPS).all()
    assert ((lp["share_import_negative_price"] >= 0) & (lp["share_import_negative_price"] <= 1)).all()
    with pytest.raises(ValueError):
        evaluate("nope", "train", n_days=1, data=sample, config=cfg)
