"""Tests for FlexHomeEnv-v0 and its building blocks (committed sample / synthetic data, no network)."""

from __future__ import annotations

import dataclasses
import math

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.env.devices import Battery
from flexpilot.env.flex_home_env import IDLE_ACTION, OBS_SIZE, STEPS_PER_EPISODE
from flexpilot.env.prices import buy_price, feed_in_price, grid_fee
from flexpilot.env.safety import clip_battery_energy

CHARGE_FULL = 4


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_hourly(sample=True)


@pytest.fixture(scope="module")
def cfg() -> HouseholdConfig:
    return load_config()


def make_env(sample: pd.DataFrame, cfg: HouseholdConfig | None = None) -> FlexHomeEnv:
    return FlexHomeEnv(data=sample, split="train", config=cfg)


def run_day(env: FlexHomeEnv, actions: list[int]) -> list[tuple[np.ndarray, float, dict]]:
    out = []
    for a in actions:
        obs, reward, terminated, truncated, info = env.step(a)
        out.append((obs, reward, info))
    assert terminated and not truncated
    return out


def synthetic_constant_price(days: int = 2, price: float = 0.1) -> pd.DataFrame:
    ts = pd.date_range("2024-01-08", periods=24 * days, freq="h", tz="Europe/Berlin").tz_convert("UTC")
    return pd.DataFrame(
        {
            "ts_utc": ts,
            "ts_local": ts.tz_convert("Europe/Berlin"),
            "price_eur_kwh": price,
            "temp_c": 5.0,
            "pv_kw": 0.0,
            "load_kw": 0.0,
        }
    )


# ---- Gymnasium API ---------------------------------------------------------------------
def test_check_env_passes(sample: pd.DataFrame) -> None:
    env = make_env(sample)
    check_env(env, skip_render_check=True)
    assert env.observation_space.shape == (OBS_SIZE,) == (35,)
    assert env.action_space.n == 5


def test_registered_env(sample: pd.DataFrame) -> None:
    env = gym.make("FlexHomeEnv-v0", data=sample, split="train")
    obs, info = env.reset(seed=1, options={"date": "2024-01-03"})
    assert obs.shape == (35,) and obs.dtype == np.float32
    assert info["date"] == "2024-01-03"


def test_reset_options_and_episode_length(sample: pd.DataFrame) -> None:
    env = make_env(sample)
    obs, _ = env.reset(seed=0, options={"date": "2024-01-05", "soc": 0.5})
    assert obs[0] == pytest.approx(0.5)
    steps = run_day(env, [IDLE_ACTION] * STEPS_PER_EPISODE)
    assert [s[2]["hour"] for s in steps] == list(range(24))
    assert {s[2]["date"] for s in steps} == {"2024-01-05"}
    for _ in range(20):
        _, info = env.reset()
        assert 0.2 <= info["soc"] <= 0.8


def test_observation_bounds_and_layout(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    no_noise = dataclasses.replace(cfg, forecast_noise=0.0)
    env = make_env(sample, no_noise)
    obs, _ = env.reset(seed=0, options={"date": "2024-01-14", "soc": 0.3})  # last day: look-ahead is padded
    assert env.observation_space.contains(obs)
    # Without noise the observed price now equals buy price / price scale.
    first = sample[sample["ts_local"].dt.strftime("%Y-%m-%d %H") == "2024-01-14 00"].iloc[0]
    expected = buy_price([first["price_eur_kwh"]], [0], cfg)[0] / 0.5
    assert obs[1] == pytest.approx(expected, rel=1e-6)
    assert list(obs[14:17]) == [1.0, 0.0, 0.0]  # 00:00 is in the low window
    assert obs[31] == pytest.approx(0.0, abs=1e-6) and obs[32] == pytest.approx(1.0)  # hour 0: sin, cos
    for _ in range(24):
        obs, *_ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)


# ---- MDP properties -------------------------------------------------------------------
def test_soc_within_limits_over_200_random_steps(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    env = make_env(sample)
    env.reset(seed=123)
    env.action_space.seed(123)
    lo, hi = cfg.battery.soc_min, cfg.battery.soc_max
    for _ in range(200):
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        assert lo - 1e-12 <= info["soc"] <= hi + 1e-12
        if terminated or truncated:
            env.reset()


def test_idle_equals_house_without_battery(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    env = make_env(sample)
    env.reset(seed=0, options={"date": "2024-01-10", "soc": 0.6})
    steps = run_day(env, [IDLE_ACTION] * STEPS_PER_EPISODE)
    hist = env.episode_history()
    assert (hist["battery_kwh"] == 0).all() and (hist["battery_grid_kwh"] == 0).all()
    assert (hist["soc"] == 0.6).all()

    day = sample[sample["ts_local"].dt.strftime("%Y-%m-%d") == "2024-01-10"]
    net = (day["load_kw"] - day["pv_kw"]).to_numpy()
    buy = buy_price(day["price_eur_kwh"], day["ts_local"].dt.hour, cfg)
    feed = feed_in_price(day["price_eur_kwh"], cfg)
    cost_without_battery = float(np.sum(buy * np.maximum(net, 0) - feed * np.maximum(-net, 0)))
    assert hist["cost_eur"].sum() == pytest.approx(cost_without_battery, rel=1e-12)
    assert sum(r for _, r, _ in steps) == pytest.approx(-cost_without_battery, rel=1e-12)


def test_energy_balance_every_step(sample: pd.DataFrame) -> None:
    env = make_env(sample)
    env.reset(seed=7)
    env.action_space.seed(7)
    for _ in range(3 * STEPS_PER_EPISODE):
        _, _, terminated, _, info = env.step(env.action_space.sample())
        lhs = info["import_kwh"] - info["export_kwh"]
        rhs = info["load_kw"] - info["pv_kw"] + info["battery_grid_kwh"]
        assert lhs == pytest.approx(rhs, abs=1e-12)
        assert min(info["import_kwh"], info["export_kwh"]) == 0
        if terminated:
            env.reset()


def test_terminal_correction_compensates_bought_energy(cfg: HouseholdConfig) -> None:
    # Same fee in every §14a window, so the buy price is constant all day.
    flat = {n: dataclasses.replace(getattr(cfg.grid_fee, n), eur_per_kwh=0.05) for n in ("low", "normal", "high")}
    flat_cfg = dataclasses.replace(cfg, grid_fee=dataclasses.replace(cfg.grid_fee, **flat))
    env = FlexHomeEnv(data=synthetic_constant_price(), split="all", config=flat_cfg)
    env.reset(seed=0, options={"date": "2024-01-08", "soc": 0.2})
    steps = run_day(env, [CHARGE_FULL] * 4 + [IDLE_ACTION] * 20)
    hist = env.episode_history()
    assert hist["soc"].iloc[-1] == pytest.approx(cfg.battery.soc_max)

    price = 0.1 + cfg.price_markup_eur_per_kwh + 0.05
    bought_kwh = hist["battery_grid_kwh"].sum()
    stored_kwh = hist["battery_kwh"].sum()
    eta = math.sqrt(cfg.battery.efficiency_roundtrip)
    assert stored_kwh == pytest.approx((cfg.battery.soc_max - 0.2) * cfg.battery.capacity_kwh)
    assert stored_kwh == pytest.approx(eta * bought_kwh)
    correction = hist["terminal_correction_eur"].iloc[-1]
    assert correction == pytest.approx(stored_kwh * price)
    # Return = only the efficiency loss and the wear; the bought energy itself is compensated.
    expected_return = -(1 - eta) * price * bought_kwh - cfg.wear_cost_eur_per_kwh * stored_kwh
    assert sum(r for _, r, _ in steps) == pytest.approx(expected_return, rel=1e-9)


def test_same_seed_same_actions_identical_episode(sample: pd.DataFrame) -> None:
    actions = list(np.random.default_rng(5).integers(0, 5, size=STEPS_PER_EPISODE))
    runs = []
    for _ in range(2):
        env = make_env(sample)
        obs0, _ = env.reset(seed=42)
        steps = run_day(env, actions)
        runs.append((obs0, steps, env.episode_history()))
    (o1, s1, h1), (o2, s2, h2) = runs
    np.testing.assert_array_equal(o1, o2)
    for (a, ra, _), (b, rb, _) in zip(s1, s2, strict=True):
        np.testing.assert_array_equal(a, b)
        assert ra == rb
    pd.testing.assert_frame_equal(h1, h2)


def test_info_keys(sample: pd.DataFrame) -> None:
    env = make_env(sample)
    env.reset(seed=0)
    *_, info = env.step(CHARGE_FULL)
    required = {"date", "hour", "soc", "action", "battery_kwh", "clipped", "import_kwh", "export_kwh",
                "buy_price", "feed_in_price", "cost_eur", "reward"}  # fmt: skip
    assert required <= set(info)


# ---- safety layer, battery, prices ------------------------------------------------------
def test_safety_clips_and_flags(cfg: HouseholdConfig) -> None:
    bat = Battery.from_config(cfg.battery)
    # Power limit (at SoC 0.2 there is room for 7.9 kWh, so the 5 kW limit binds).
    value, clipped = clip_battery_energy(50.0, bat, soc=0.2)
    assert clipped and value == pytest.approx(cfg.battery.max_power_kw)
    # SoC upper limit: from 0.9 only (0.95 - 0.9) * C / eta can be charged.
    value, clipped = clip_battery_energy(5.0, bat, soc=0.9)
    assert clipped and value == pytest.approx(0.05 * 10 / bat.eta)
    # SoC lower limit.
    value, clipped = clip_battery_energy(-5.0, bat, soc=0.12)
    assert clipped and value == pytest.approx(-0.02 * 10 * bat.eta)
    # Feasible request passes unchanged.
    assert clip_battery_energy(-2.5, bat, soc=0.5) == (-2.5, False)


def test_battery_apply_efficiency(cfg: HouseholdConfig) -> None:
    bat = Battery.from_config(cfg.battery, soc=0.5)
    stored, grid, soc = bat.apply(2.0)
    assert grid == 2.0 and stored == pytest.approx(bat.eta * 2.0) and soc == pytest.approx(0.5 + bat.eta * 0.2)
    stored, grid, soc = bat.apply(-2.0)
    assert grid == -2.0 and stored == pytest.approx(-2.0 / bat.eta)
    # Round trip: 2 kWh in, 2 kWh out leaves the SoC lower by the round-trip loss.
    assert soc == pytest.approx(0.5 + (bat.eta - 1 / bat.eta) * 0.2)
    _, grid, soc = bat.apply(100.0)
    assert grid == pytest.approx(cfg.battery.max_power_kw) or soc == cfg.battery.soc_max


def test_prices(cfg: HouseholdConfig) -> None:
    assert list(grid_fee([3, 10, 17], cfg)) == [0.03, 0.08, 0.15]
    buy = buy_price([0.1, -0.05], [17, 3], cfg)
    assert buy == pytest.approx([0.1 + 0.18 + 0.15, -0.05 + 0.18 + 0.03])
    assert list(feed_in_price([0.1, -0.01, 0.0], cfg)) == [0.0786, 0.0, 0.0786]
    no_rule = dataclasses.replace(cfg, no_feed_in_at_negative_price=False)
    assert list(feed_in_price([-0.01], no_rule)) == [0.0786]
