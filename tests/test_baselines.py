"""Tests for the rule baselines, the LP optimum and the evaluation (sample / synthetic data)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from flexpilot.baselines.lp_optimum import LPOptimumPolicy, solve_day, solve_env_day
from flexpilot.baselines.rules import IdlePolicy, PriceThresholdPolicy, SelfConsumptionPolicy
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import Mode
from flexpilot.env.flows import energy_flows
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
    flat = {n: dataclasses.replace(getattr(cfg.grid_fee, n), eur_per_kwh=0.05) for n in ("low", "standard", "high")}
    flat_cfg = dataclasses.replace(cfg, grid_fee=dataclasses.replace(cfg.grid_fee, **flat))
    ts = pd.date_range("2024-01-08", periods=48, freq="h", tz="Europe/Berlin").tz_convert("UTC")
    data = pd.DataFrame({"ts_utc": ts, "ts_local": ts.tz_convert("Europe/Berlin"), "price_eur_kwh": 0.1,
                         "temp_c": 5.0, "pv_kw": pv, "load_kw": load})  # fmt: skip
    return FlexHomeEnv(data=data, split="all", config=flat_cfg), flat_cfg


def test_lp_net_cost_not_above_any_rule_on_all_sample_days(env: FlexHomeEnv, cfg: HouseholdConfig) -> None:
    rules = [IdlePolicy(cfg), SelfConsumptionPolicy(cfg), PriceThresholdPolicy(cfg)]
    for day in [d.isoformat() for d in env.days]:
        for soc in (0.2, 0.5, 0.9):
            rule_costs = [-run_episode(env, p, day, soc)["reward"].sum() for p in rules]
            env.reset(seed=0, options={"date": day, "soc": soc})
            lp = solve_env_day(env)
            assert lp.status == "Optimal"
            assert all(lp.objective_eur <= c + EPS for c in rule_costs), (day, soc, lp.objective_eur, rule_costs)


@pytest.mark.parametrize("day", DAYS)
def test_lp_respects_limits_and_replays_exactly(env: FlexHomeEnv, cfg: HouseholdConfig, day: str) -> None:
    env.reset(seed=0, options={"date": day, "soc": 0.3})
    lp = solve_env_day(env)
    s, b = lp.schedule, cfg.battery
    assert len(s) == 24
    assert (s["soc"] >= b.soc_min - EPS).all() and (s["soc"] <= b.soc_max + EPS).all()
    assert (s["battery_grid_kwh"].abs() <= b.max_power_kw + EPS).all()
    assert (np.minimum(s["import_kwh"], s["export_kwh"]) <= EPS).all()
    for r in s.to_dict("records"):  # like the env's modes, the LP never discharges into the grid
        assert energy_flows(r["pv_kw"], r["load_kw"], r["battery_grid_kwh"])["battery_grid"] == 0.0
    # The same schedule played through the env gives the same costs and is never clipped.
    hist = run_episode(env, LPOptimumPolicy(cfg), day, 0.3)
    assert not hist["clipped"].any()
    assert hist["cost_eur"].sum() == pytest.approx(lp.cost_eur, abs=1e-6)
    assert -hist["reward"].sum() == pytest.approx(lp.objective_eur, abs=1e-6)
    np.testing.assert_allclose(hist["soc"], s["soc"], atol=1e-7)


def test_rules_return_modes(env: FlexHomeEnv, cfg: HouseholdConfig) -> None:
    env.reset(seed=0, options={"date": DAYS[0], "soc": 0.5})
    assert IdlePolicy(cfg).act(None, env) == Mode.HOLD
    assert SelfConsumptionPolicy(cfg).act(None, env) == Mode.AUTO
    assert PriceThresholdPolicy(cfg).act(None, env) in (Mode.AUTO, Mode.GRID_FULL)


def test_self_consumption_never_charges_from_grid(env: FlexHomeEnv, cfg: HouseholdConfig) -> None:
    policy = SelfConsumptionPolicy(cfg)
    charged = discharged = 0.0
    for day in [d.isoformat() for d in env.days]:
        hist = run_episode(env, policy, day, 0.2)
        assert (hist["mode"] == "AUTO").all()
        for r in hist.to_dict("records"):
            f = energy_flows(r["pv_kw"], r["load_kw"], r["battery_grid_kwh"])
            assert f["grid_battery"] == 0.0 and f["battery_grid"] == 0.0
            charged += f["pv_battery"]
            discharged += f["battery_house"]
    assert charged > 0 and discharged > 0  # it stores PV and covers the evening load


def test_price_threshold_rule(env: FlexHomeEnv, cfg: HouseholdConfig) -> None:
    rule = PriceThresholdPolicy(cfg)
    grid_hours = 0
    for day in [d.isoformat() for d in env.days]:
        hist = run_episode(env, rule, day, 0.3)
        lo, hi = np.quantile(hist["buy_price"], [0.25, 0.75])
        rt, wear = cfg.battery.efficiency_roundtrip, cfg.wear_cost_eur_per_kwh
        expect_grid = (hist["buy_price"] <= lo) & (hi * rt - hist["buy_price"] > 2 * wear)
        assert (hist.loc[expect_grid, "mode"] == "GRID_FULL").all()
        assert (hist.loc[~expect_grid, "mode"] == "AUTO").all()
        grid_hours += int(expect_grid.sum())
        for r in hist.to_dict("records"):
            assert energy_flows(r["pv_kw"], r["load_kw"], r["battery_grid_kwh"])["battery_grid"] == 0.0
    assert grid_hours > 0


def test_price_threshold_flat_day_is_self_consumption_and_not_better_than_lp(cfg: HouseholdConfig) -> None:
    env, flat_cfg = flat_env(cfg, pv=0.0, load=0.5)
    hist = run_episode(env, PriceThresholdPolicy(flat_cfg), "2024-01-08", 0.5)
    assert (hist["mode"] == "AUTO").all()  # no price spread -> never grid-charges
    assert (hist["battery_grid_kwh"] <= 0).all()
    env.reset(seed=0, options={"date": "2024-01-08", "soc": 0.5})
    assert -hist["reward"].sum() >= solve_env_day(env).objective_eur - EPS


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
