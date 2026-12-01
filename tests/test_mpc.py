"""Tests for the MPC baseline (rolling-horizon LP with noisy forecasts) on the committed 14-day sample."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from flexpilot.agents.shield import shielded
from flexpilot.baselines.ev_rules import EVSmartPVDayPlanPolicy
from flexpilot.baselines.lp_optimum import LPOptimumPolicy, solve_day
from flexpilot.baselines.mpc import MPCPolicy, obs_forecasts
from flexpilot.baselines.rules import SelfConsumptionPolicy
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.env.ev_schedule import ev_day
from flexpilot.eval.evaluate import evaluate_with_hours


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_hourly(sample=True)


def _cfg(layer: str, noise: float) -> HouseholdConfig:
    cfg = load_config(PROJECT_ROOT / "configs" / ("household_layer_b.yaml" if layer == "B" else "household_default.yaml"))
    return dataclasses.replace(cfg, forecast_noise=noise)


def _env(sample: pd.DataFrame, layer: str, noise: float) -> FlexHomeEnv:
    return FlexHomeEnv(data=sample, split="train", config=_cfg(layer, noise))


def _cost(policy: object, env: FlexHomeEnv, seed: int = 0) -> float:
    return float(evaluate_with_hours(policy, env, 0.5, seed=seed)[0]["net_cost_eur"].mean())


def test_noise0_mpc_lies_between_lp_and_self_consumption(sample: pd.DataFrame) -> None:
    env = _env(sample, "A", 0.0)
    cfg = env.cfg
    lp, sc = _cost(LPOptimumPolicy(cfg), env), _cost(SelfConsumptionPolicy(cfg), env)
    full, one_hour = _cost(MPCPolicy(cfg), env), _cost(MPCPolicy(cfg, horizon_h=1), env)
    assert lp <= full <= sc
    assert lp <= one_hour  # the perfect-foresight LP is a lower bound for every horizon
    # A one-hour horizon is myopic: on this sample it is even worse than SelfConsumption (1.540 vs 1.427 EUR/day).
    assert full < one_hour


def test_layer_b_shielded_mpc_misses_no_departure_and_beats_the_rule(sample: pd.DataFrame) -> None:
    env = _env(sample, "B", 0.10)
    per_day, _ = evaluate_with_hours(shielded(MPCPolicy(env.cfg), env.cfg), env, 0.5, seed=0)
    lp = _cost(LPOptimumPolicy(env.cfg), env)
    rule = _cost(EVSmartPVDayPlanPolicy(env.cfg), env)
    assert per_day["ev_departures_below_target"].sum() == 0
    assert lp <= per_day["net_cost_eur"].mean() <= rule


def test_same_seed_same_result_and_seed_matters(sample: pd.DataFrame) -> None:
    env = _env(sample, "A", 0.25)
    a = _cost(MPCPolicy(env.cfg), env, seed=3)
    assert a == _cost(MPCPolicy(env.cfg), env, seed=3)
    assert a != _cost(MPCPolicy(env.cfg), env, seed=4)


def test_prices_never_noised_now_measured_future_noisy(sample: pd.DataFrame) -> None:
    env = _env(sample, "A", 0.25)
    obs, _ = env.reset(seed=1, options={"date": env.days[0].isoformat(), "soc": 0.5})
    mpc = MPCPolicy(env.cfg)
    mpc.reset(env, 1)
    for _ in range(5):
        obs, *_ = env.step(1)
    truth = env.day_inputs().iloc[env.t :].reset_index(drop=True)
    fc = mpc.forecast(obs, env)
    for col in ("hour", "day_ahead_eur_kwh", "buy_price", "feed_in_price"):
        assert np.array_equal(fc[col].to_numpy(), truth[col].to_numpy())  # prices exact
    assert fc.loc[0, "pv_kw"] == truth.loc[0, "pv_kw"] and fc.loc[0, "load_kw"] == truth.loc[0, "load_kw"]  # measured
    assert not np.allclose(fc["load_kw"].to_numpy()[1:], truth["load_kw"].to_numpy()[1:])  # future noisy
    # Hours +1..+6 are exactly the agent's noisy observation.
    pv_obs, load_obs = obs_forecasts(obs, env.cfg)
    assert np.allclose(fc["pv_kw"].to_numpy()[1:7], pv_obs[1:7]) and np.allclose(fc["load_kw"].to_numpy()[1:7], load_obs[1:7])


def test_noise0_forecast_is_the_truth(sample: pd.DataFrame) -> None:
    env = _env(sample, "A", 0.0)
    obs, _ = env.reset(seed=0, options={"date": env.days[2].isoformat(), "soc": 0.5})
    mpc = MPCPolicy(env.cfg)
    mpc.reset(env, 0)
    pd.testing.assert_frame_equal(mpc.forecast(obs, env), env.day_inputs().reset_index(drop=True))
    pv_obs, load_obs = obs_forecasts(obs, env.cfg)  # the decoded observation is the truth too (float32)
    truth = env.day_inputs()
    assert np.allclose(pv_obs, truth["pv_kw"].to_numpy()[:7], atol=1e-5)
    assert np.allclose(load_obs, truth["load_kw"].to_numpy()[:7], atol=1e-5)


@pytest.mark.parametrize("t0", [5, 12, 20])
def test_tail_of_the_optimal_day_is_optimal(sample: pd.DataFrame, t0: int) -> None:
    """Bellman: re-solving from hour t0 in the optimal state, with the day's terminal reference, gives the same tail."""
    env = _env(sample, "A", 0.0)
    env.reset(seed=0, options={"date": env.days[4].isoformat(), "soc": 0.5})
    day = env.day_inputs().reset_index(drop=True)
    full = solve_day(day, env.cfg, 0.5)
    buy = day["buy_price"].to_numpy()
    tail = solve_day(day.iloc[t0:].reset_index(drop=True), env.cfg, float(full.schedule["soc"].iloc[t0 - 1]), t0=t0,
                     terminal_ref_soc=0.5, price_ref=(float(buy.min()), float(buy.mean())))  # fmt: skip
    assert tail.objective_eur == pytest.approx(float(-full.schedule["reward"].iloc[t0:].sum()), abs=1e-3)


@pytest.mark.parametrize("t0", [3, 12, 21])
def test_tail_of_the_optimal_day_is_optimal_layer_b(sample: pd.DataFrame, t0: int) -> None:
    env = _env(sample, "B", 0.0)
    date = next(d for d in env.days if ev_day(d, env.cfg.ev.schedule).has_trip)
    env.reset(seed=0, options={"date": date.isoformat(), "soc": 0.5, "ev_soc": 0.5})
    day = env.day_inputs().reset_index(drop=True)
    kw = {"ev_cfg": env.cfg.ev, "ev_day": env.ev_schedule}
    full = solve_day(day, env.cfg, 0.5, ev_start_soc=0.5, **kw)  # type: ignore[arg-type]
    buy = day["buy_price"].to_numpy()
    s = full.schedule
    tail = solve_day(day.iloc[t0:].reset_index(drop=True), env.cfg, float(s["soc"].iloc[t0 - 1]), t0=t0,
                     ev_start_soc=float(s["ev_soc"].iloc[t0 - 1]), terminal_ref_soc=0.5, ev_terminal_ref_soc=0.5,
                     price_ref=(float(buy.min()), float(buy.mean())), **kw)  # type: ignore[arg-type]  # fmt: skip
    assert tail.objective_eur == pytest.approx(float(-s["reward"].iloc[t0:].sum()), abs=1e-3)


def test_first_hour_matches_the_whole_day_lp(sample: pd.DataFrame) -> None:
    env = _env(sample, "A", 0.0)
    obs, _ = env.reset(seed=0, options={"date": env.days[1].isoformat(), "soc": 0.5})
    mpc = MPCPolicy(env.cfg)
    mpc.reset(env, 0)
    lp = LPOptimumPolicy(env.cfg)
    lp.reset(env, 0)
    assert lp.result is not None
    assert mpc.plan(obs, env).objective_eur == pytest.approx(lp.result.objective_eur, abs=1e-6)


def test_horizon_must_be_positive() -> None:
    with pytest.raises(ValueError):
        MPCPolicy(load_config(), horizon_h=0)
