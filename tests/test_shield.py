"""Tests for the EV safety shield (sample data, CPU)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flexpilot.agents.shield import EVSafetyShield, must_charge_now, shielded
from flexpilot.baselines.rules import SelfConsumptionPolicy
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.env.ev_schedule import EVDay
from flexpilot.eval.evaluate import evaluate


class NeverCharge:
    """Battery AUTO, EV OFF in every hour: misses every departure on its own."""

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        return None

    def act(self, obs: object, env: FlexHomeEnv) -> np.ndarray:
        return np.array([1, 0], dtype=np.int64)


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_hourly(sample=True)


@pytest.fixture(scope="module")
def cfg_b() -> HouseholdConfig:
    return load_config(PROJECT_ROOT / "configs" / "household_layer_b.yaml")


def play(env: FlexHomeEnv, policy: object, ev_soc: float, trip=(7, 17, 5.0)) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    env.reset(seed=0, options={"date": env.days[1].isoformat(), "soc": 0.5, "ev_soc": ev_soc})
    env._ev_day = EVDay(env.date, *trip) if trip else EVDay(env.date, None, None, 0.0)
    policy.reset(env, 0)  # type: ignore[attr-defined]
    obs, done = None, False
    while not done:
        obs, _, terminated, truncated, _ = env.step(policy.act(obs, env))  # type: ignore[attr-defined]
        done = terminated or truncated
    return env.episode_history()


def test_shield_reaches_the_target_where_the_policy_never_charges(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    env = FlexHomeEnv(data=sample, split="train", config=cfg_b)
    plain = play(env, NeverCharge(), ev_soc=0.3)
    assert plain["ev_shortfall_kwh"].sum() == pytest.approx(30.0)  # (0.8 - 0.3) * 60 kWh missing
    safe = play(env, EVSafetyShield(NeverCharge(), cfg_b), ev_soc=0.3)
    assert safe["ev_shortfall_kwh"].sum() == pytest.approx(0.0, abs=1e-6)
    overrides = safe[safe["shield_override"]]
    assert 3 <= len(overrides) <= 4 and (overrides["ev_mode"] == "FAST").all()  # 30 kWh / 9.9 per hour, last hours
    assert (overrides["hour"] < 7).all() and overrides["hour"].max() == 6  # only before the departure at 07:00
    assert not plain["shield_override"].any()


def test_shield_never_overrides_when_away_or_nothing_needed(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    env = FlexHomeEnv(data=sample, split="train", config=cfg_b)
    full = play(env, EVSafetyShield(NeverCharge(), cfg_b), ev_soc=0.8)  # target already reached: need 0
    assert not full["shield_override"].any()
    low = play(env, EVSafetyShield(NeverCharge(), cfg_b), ev_soc=0.3)
    away = low[(low["hour"] >= 7) & (low["hour"] < 17)]
    assert not away["shield_override"].any() and (away["ev_charge_kwh"] == 0).all()
    assert not low[low["hour"] >= 17]["shield_override"].any()  # no departure ahead after the arrival
    no_trip = play(env, EVSafetyShield(NeverCharge(), cfg_b), ev_soc=0.3, trip=None)  # home all day, no departure
    assert not no_trip["shield_override"].any()


def test_must_charge_now_condition(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    env = FlexHomeEnv(data=sample, split="train", config=cfg_b)
    env.reset(seed=0, options={"date": env.days[1].isoformat(), "soc": 0.5, "ev_soc": 0.3})
    env._ev_day = EVDay(env.date, 7, 17, 5.0)  # needs 30 kWh stored, e_fast = 9.9 kWh
    flags = []
    for _ in range(7):
        flags.append(must_charge_now(env, 0.5))
        env.step([1, 0])
    # need 30 > (7 - t - 1) * 9.9 - 0.5  <=>  t >= 3 (hours_left 4: 29.7 - 0.5 = 29.2 < 30)
    assert flags == [False, False, False, True, True, True, True]


def test_shield_is_a_noop_in_layer_a(sample: pd.DataFrame) -> None:
    cfg_a = load_config()
    env = FlexHomeEnv(data=sample, split="train", config=cfg_a)
    plain = evaluate(SelfConsumptionPolicy(cfg_a), env=env)["net_cost_eur"].to_numpy()
    safe = evaluate(shielded(SelfConsumptionPolicy(cfg_a), cfg_a), env=env)["net_cost_eur"].to_numpy()
    assert np.array_equal(plain, safe)
