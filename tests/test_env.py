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
from flexpilot.env.flex_home_env import (
    HOLD,
    OBS_DELTA_SOC,
    OBS_HOUR,
    OBS_LOAD,
    OBS_PRICE,
    OBS_PV,
    OBS_SIZE,
    OBS_WEEKDAY,
    OBS_WINDOW,
    POWER_HORIZON_H,
    PRICE_HORIZON_H,
    STEPS_PER_EPISODE,
    Mode,
    mode_request,
    terminal_value,
)
from flexpilot.env.flows import energy_flows
from flexpilot.env.prices import WINDOWS, buy_price, feed_in_price, grid_fee, window_index
from flexpilot.env.safety import clip_battery_energy

GRID_HALF = int(Mode.GRID_HALF)
GRID_FULL = int(Mode.GRID_FULL)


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
    assert env.observation_space.shape == (OBS_SIZE,) == (47,)
    assert env.action_space.n == 5


def test_registered_env(sample: pd.DataFrame) -> None:
    env = gym.make("FlexHomeEnv-v0", data=sample, split="train")
    obs, info = env.reset(seed=1, options={"date": "2024-01-03"})
    assert obs.shape == (47,) and obs.dtype == np.float32
    assert info["date"] == "2024-01-03"


def test_reset_options_and_episode_length(sample: pd.DataFrame) -> None:
    env = make_env(sample)
    obs, _ = env.reset(seed=0, options={"date": "2024-01-05", "soc": 0.5})
    assert obs[0] == pytest.approx(0.5)
    steps = run_day(env, [HOLD] * STEPS_PER_EPISODE)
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
    expected = buy_price([first["price_eur_kwh"]], [0], [1], cfg)[0] / 0.5
    assert obs[OBS_PRICE] == pytest.approx(expected, rel=1e-6)
    assert list(obs[OBS_WINDOW : OBS_WINDOW + 3]) == [0.0, 1.0, 0.0]  # 00:00 in January is standard (NT is 01-05)
    assert obs[OBS_HOUR] == pytest.approx(0.0, abs=1e-6) and obs[OBS_HOUR + 1] == pytest.approx(1.0)  # hour 0
    assert obs[OBS_DELTA_SOC] == pytest.approx(0.0)  # delta_soc at the start
    assert OBS_DELTA_SOC == OBS_SIZE - 1  # delta_soc stays last
    env.step(int(Mode.GRID_FULL))
    obs, *_ = env.step(int(Mode.GRID_FULL))
    assert obs[OBS_DELTA_SOC] == pytest.approx(env.battery.soc - 0.3) and obs[OBS_DELTA_SOC] > 0
    for _ in range(STEPS_PER_EPISODE - 2):
        obs, *_ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)


def test_observation_block_layout() -> None:
    assert PRICE_HORIZON_H + 1 == 24  # buy price now + next 23 h
    assert (OBS_PRICE, OBS_WINDOW, OBS_PV, OBS_LOAD, OBS_HOUR, OBS_WEEKDAY, OBS_DELTA_SOC) == (
        1,
        25,
        28,
        35,
        42,
        44,
        46,
    )
    assert OBS_PV - OBS_WINDOW == len(WINDOWS) and OBS_LOAD - OBS_PV == POWER_HORIZON_H + 1 == OBS_HOUR - OBS_LOAD


def _obs_at(env: FlexHomeEnv, date: str, hour: int, seed: int) -> np.ndarray:
    """Observation at ``hour`` of ``date`` after playing HOLD (keeps SoC fixed, no extra randomness)."""
    obs, _ = env.reset(seed=seed, options={"date": date, "soc": 0.5})
    for _ in range(hour):
        obs, *_ = env.step(HOLD)
    return obs


@pytest.mark.parametrize("hour", [0, 9, 15])
def test_prices_are_known_exact_and_noise_free(sample: pd.DataFrame, cfg: HouseholdConfig, hour: int) -> None:
    """Same price block for every seed and every noise level, equal to the true buy prices (24 h)."""
    date, next_date = "2024-01-05", "2024-01-06"
    truth_env = make_env(sample, dataclasses.replace(cfg, forecast_noise=0.0))
    truth_env.reset(seed=0, options={"date": next_date, "soc": 0.5})
    tomorrow = truth_env.day_inputs()["buy_price"].to_numpy()
    truth_env.reset(seed=0, options={"date": date, "soc": 0.5})
    today = truth_env.day_inputs()["buy_price"].to_numpy()
    # Hours past midnight come from the next day's (already published) prices.
    expected = np.concatenate([today[hour:], tomorrow[:hour]]) / 0.5

    blocks = []
    for noise in (0.0, 0.1, 0.4):
        env = make_env(sample, dataclasses.replace(cfg, forecast_noise=noise))
        for seed in (0, 1, 2):
            blocks.append(_obs_at(env, date, hour, seed)[OBS_PRICE:OBS_WINDOW])
    for block in blocks:
        assert block.shape == (24,)
        np.testing.assert_allclose(block, expected, rtol=1e-6)


def test_pv_and_load_forecasts_stay_noisy(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    date, hour = "2024-01-05", 9  # PV > 0 in the next hours
    exact = _obs_at(make_env(sample, dataclasses.replace(cfg, forecast_noise=0.0)), date, hour, seed=0)
    noisy_env = make_env(sample, dataclasses.replace(cfg, forecast_noise=0.1))
    a, b = (_obs_at(noisy_env, date, hour, seed=s) for s in (1, 2))
    for start in (OBS_PV, OBS_LOAD):
        now, future = start, slice(start + 1, start + POWER_HORIZON_H + 1)
        assert a[now] == pytest.approx(exact[now]) and b[now] == pytest.approx(exact[now])  # "now" is measured
        mask = exact[future] > 0  # multiplicative noise: zero stays zero
        assert mask.any()
        assert not np.allclose(a[future][mask], exact[future][mask])
        assert not np.allclose(a[future][mask], b[future][mask])
    # Same seed -> same noise.
    np.testing.assert_array_equal(a, _obs_at(noisy_env, date, hour, seed=1))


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
    steps = run_day(env, [HOLD] * STEPS_PER_EPISODE)
    hist = env.episode_history()
    assert (hist["battery_kwh"] == 0).all() and (hist["battery_grid_kwh"] == 0).all()
    assert (hist["soc"] == 0.6).all()

    day = sample[sample["ts_local"].dt.strftime("%Y-%m-%d") == "2024-01-10"]
    net = (day["load_kw"] - day["pv_kw"]).to_numpy()
    buy = buy_price(day["price_eur_kwh"], day["ts_local"].dt.hour, day["ts_local"].dt.month, cfg)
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


def test_terminal_value_of_bought_energy_is_asymmetric(cfg: HouseholdConfig) -> None:
    # Same fee in every §14a window, so the buy price is constant all day.
    flat = {n: dataclasses.replace(getattr(cfg.grid_fee, n), eur_per_kwh=0.05) for n in ("low", "standard", "high")}
    flat_cfg = dataclasses.replace(cfg, grid_fee=dataclasses.replace(cfg.grid_fee, **flat))
    env = FlexHomeEnv(data=synthetic_constant_price(), split="all", config=flat_cfg)
    env.reset(seed=0, options={"date": "2024-01-08", "soc": 0.2})
    steps = run_day(env, [GRID_FULL] * 4 + [HOLD] * 20)
    hist = env.episode_history()
    assert hist["soc"].iloc[-1] == pytest.approx(cfg.battery.soc_max)
    assert list(hist["mode"][:5]) == ["GRID_FULL"] * 4 + ["HOLD"]

    price = cfg.vat * (0.1 + cfg.levies_eur_per_kwh + cfg.supplier_margin_eur_per_kwh + 0.05)  # flat: p_min == p_mean
    bought_kwh = hist["battery_grid_kwh"].sum()
    stored_kwh = hist["battery_kwh"].sum()
    eta = math.sqrt(cfg.battery.efficiency_roundtrip)
    assert stored_kwh == pytest.approx((cfg.battery.soc_max - 0.2) * cfg.battery.capacity_kwh)
    assert stored_kwh == pytest.approx(eta * bought_kwh)
    correction = hist["terminal_correction_eur"].iloc[-1]
    assert correction == pytest.approx(stored_kwh * eta * price)
    # A stored kWh is credited only at η * p_min: the round-trip loss and the wear remain as a cost.
    expected_return = -(1 - eta**2) * price * bought_kwh - cfg.wear_cost_eur_per_kwh * stored_kwh
    assert sum(r for _, r, _ in steps) == pytest.approx(expected_return, rel=1e-9)
    assert expected_return < 0


def test_terminal_value_function() -> None:
    eta = math.sqrt(0.9)
    assert terminal_value(2.0, eta, p_min=0.2, p_mean=0.3) == pytest.approx(2.0 * eta * 0.2)
    assert terminal_value(-2.0, eta, p_min=0.2, p_mean=0.3) == pytest.approx(-2.0 / eta * 0.3)
    assert terminal_value(0.0, eta, 0.2, 0.3) == 0.0
    # Concave: a surplus kWh is worth less than a missing kWh costs.
    assert terminal_value(1.0, eta, 0.3, 0.3) < -terminal_value(-1.0, eta, 0.3, 0.3)


@pytest.mark.parametrize(
    ("mode", "pv", "load", "expected"),
    [
        (Mode.HOLD, 3.0, 1.0, 0.0),
        (Mode.AUTO, 3.0, 1.0, 2.0),
        (Mode.AUTO, 0.2, 1.0, -0.8),
        (Mode.SAVE_PV, 3.0, 1.0, 2.0),
        (Mode.SAVE_PV, 0.2, 1.0, 0.0),
        (Mode.GRID_HALF, 0.0, 1.0, 2.5),
        (Mode.GRID_HALF, 4.0, 0.5, 3.5),  # PV surplus above 2.5 kWh is taken
        (Mode.GRID_FULL, 0.0, 1.0, 5.0),
        (Mode.GRID_FULL, 9.0, 0.5, 5.0),  # capped at max power
    ],
)
def test_mode_request(mode: Mode, pv: float, load: float, expected: float) -> None:
    assert mode_request(mode, pv, load, max_power_kw=5.0) == pytest.approx(expected)


def run_modes(env: FlexHomeEnv, modes: list[int], date: str, soc: float) -> pd.DataFrame:
    env.reset(seed=0, options={"date": date, "soc": soc})
    for m in modes:
        env.step(m)
    return env.episode_history()


def test_auto_never_charges_from_grid_nor_exports_battery(sample: pd.DataFrame) -> None:
    env = make_env(sample)
    for date in env.days:
        for soc in (0.1, 0.5, 0.95):
            hist = run_modes(env, [Mode.AUTO] * 24, date.isoformat(), soc)
            for r in hist.to_dict("records"):
                f = energy_flows(r["pv_kw"], r["load_kw"], r["battery_grid_kwh"])
                assert f["grid_battery"] == 0.0 and f["battery_grid"] == 0.0
            # Exact self-consumption: whenever not clipped, the grid exchange is zero.
            unclipped = hist[~hist["clipped"]]
            assert ((unclipped["import_kwh"] + unclipped["export_kwh"]) < 1e-9).all()


def test_save_pv_never_discharges_and_no_mode_exports_battery(sample: pd.DataFrame) -> None:
    env = make_env(sample)
    rng = np.random.default_rng(0)
    for date in env.days:
        hist = run_modes(env, [Mode.SAVE_PV] * 24, date.isoformat(), 0.5)
        assert (hist["battery_grid_kwh"] >= 0).all()
        hist = run_modes(env, list(rng.integers(0, 5, size=24)), date.isoformat(), float(rng.uniform(0.1, 0.95)))
        for r in hist.to_dict("records"):
            assert energy_flows(r["pv_kw"], r["load_kw"], r["battery_grid_kwh"])["battery_grid"] == 0.0


def test_grid_modes_charge_requested_amount_unless_clipped(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    env = make_env(sample)
    p = cfg.battery.max_power_kw
    for date in env.days[:5]:
        for mode, frac in ((Mode.GRID_HALF, 0.5), (Mode.GRID_FULL, 1.0)):
            hist = run_modes(env, [mode] * 24, date.isoformat(), 0.1)
            expected = np.minimum(np.maximum(frac * p, hist["pv_kw"] - hist["load_kw"]), p)
            np.testing.assert_allclose(hist["request_kwh"], expected)
            ok = ~hist["clipped"]
            assert ok.any() and hist["clipped"].any()  # fills up, then the safety layer clips
            np.testing.assert_allclose(hist.loc[ok, "battery_grid_kwh"], expected[ok])
            assert (hist.loc[hist["clipped"], "battery_grid_kwh"] < expected[hist["clipped"]]).all()


def test_buying_and_holding_never_pays(sample: pd.DataFrame) -> None:
    """Grid-charging in any hour and holding the energy to midnight never beats doing nothing."""
    env = make_env(sample)
    checked = 0
    for date in env.days:
        base = run_modes(env, [HOLD] * 24, date.isoformat(), 0.5)["reward"].sum()
        assert (env.day_inputs()["buy_price"] > 0).all()
        for h in range(24):
            for mode in (GRID_HALF, GRID_FULL):
                modes = [HOLD] * 24
                modes[h] = mode
                hist = run_modes(env, modes, date.isoformat(), 0.5)
                if hist["pv_kw"].iloc[h] > hist["load_kw"].iloc[h]:
                    continue  # that would be storing PV, not buying
                assert hist["reward"].sum() <= base + 1e-12, (date, h, mode)
                checked += 1
    assert checked > 500


@pytest.mark.parametrize("charge_first", [False, True], ids=["from_start_soc", "after_grid_charging"])
def test_dumping_at_2300_never_pays(sample: pd.DataFrame, charge_first: bool) -> None:
    """Emptying the battery into the grid at 23:00 (only possible via step_energy) never pays."""
    env = make_env(sample)
    for date in env.days:
        for soc in (0.5, 0.95):
            prefix = [GRID_FULL] + [HOLD] * 22 if charge_first else [HOLD] * 23
            hold = run_modes(env, [*prefix, HOLD], date.isoformat(), soc)["reward"].sum()
            run_modes(env, prefix, date.isoformat(), soc)
            env.step_energy(-env.battery.max_power_kw)
            hist = env.episode_history()
            assert hist["battery_grid_kwh"].iloc[-1] < 0
            assert hist["reward"].sum() <= hold + 1e-12, (date, soc)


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
    *_, info = env.step(GRID_FULL)
    required = {"date", "hour", "soc", "action", "mode", "battery_kwh", "clipped", "import_kwh", "export_kwh",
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
    # Netze BW §14a Modul 3 (2026, tariff netzebw_2026_v2): NT 0.0303, ST 0.0757, HT 0.1106 EUR/kWh, active in all quarters.
    assert list(grid_fee([3, 10, 17], [1, 1, 1], cfg)) == [0.0757, 0.0303, 0.1106]
    buy = buy_price([0.1, -0.05], [17, 3], [1, 1], cfg)
    assert buy == pytest.approx([1.19 * (0.1 + 0.06662 + 0.025 + 0.1106), 1.19 * (-0.05 + 0.06662 + 0.025 + 0.0757)])
    assert list(feed_in_price([0.1, -0.01, 0.0], cfg)) == [0.0786, 0.0, 0.0786]
    no_rule = dataclasses.replace(cfg, no_feed_in_at_negative_price=False)
    assert list(feed_in_price([-0.01], no_rule)) == [0.0786]


def test_buy_price_formula_hand_examples(cfg: HouseholdConfig) -> None:
    # buy = vat * (day_ahead + levies + supplier_margin + grid_fee_14a)
    assert cfg.vat == 1.19
    assert cfg.levies_eur_per_kwh == pytest.approx(0.0205 + 0.01666 + 0.01559 + 0.00446 + 0.00941)
    assert cfg.levies_eur_per_kwh == pytest.approx(0.06662)
    assert cfg.supplier_margin_eur_per_kwh == 0.025
    # Standard hour 08:00 (ST 0.0757): 1.19 * (0.10 + 0.06662 + 0.025 + 0.0757) = 1.19 * 0.26732 = 0.318111 (by hand)
    st = buy_price([0.10], [8], [1], cfg)[0]
    assert st == pytest.approx(0.3181108, abs=1e-7)
    assert round(st, 4) == 0.3181
    # Negative day-ahead at 12:00 in January (NT 0.0303): VAT applies to the negative net price too.
    # 1.19 * (-0.20 + 0.06662 + 0.025 + 0.0303) = 1.19 * -0.07808 = -0.0929152 (by hand)
    neg = buy_price([-0.20], [12], [1], cfg)[0]
    assert neg == pytest.approx(-0.0929152, abs=1e-7) and neg < 0
    # Feed-in has no VAT (small PV, §12(3) UStG).
    assert feed_in_price([0.10], cfg)[0] == 0.0786


def test_grid_fee_tiers_map_every_hour_and_are_active_in_all_quarters(cfg: HouseholdConfig) -> None:
    """Official Netze BW 2026 Modul 3: NT 10-14, HT 17-22, ST otherwise; active in Q1-Q4."""
    assert cfg.tariff_version == "netzebw_2026_v2" and cfg.grid_fee.active_quarters == (1, 2, 3, 4)
    expected = {h: "low" if 10 <= h < 14 else "high" if 17 <= h < 22 else "standard" for h in range(24)}
    for month in range(1, 13):  # every quarter
        assert {h: cfg.grid_fee.window_for(h, month) for h in range(24)} == expected
        assert [WINDOWS[i] for i in window_index(np.arange(24), month, cfg)] == list(expected.values())
    assert [h for h, n in expected.items() if n == "low"] == [10, 11, 12, 13]
    assert [h for h, n in expected.items() if n == "high"] == [17, 18, 19, 20, 21]
    nt, st, ht = 0.0303, 0.0757, 0.1106
    assert [cfg.grid_fee.fee_for_hour(h, 7) for h in (9, 10, 13, 14, 16, 17, 21, 22)] == [st, nt, nt, st, st, ht, ht, st]
    assert list(grid_fee([12, 18, 23], [7, 11, 1], cfg)) == [nt, ht, st]


def test_inactive_quarters_are_all_standard_when_configured(cfg: HouseholdConfig) -> None:
    """active_quarters stays configurable (other grid operators: Q1 + Q4 only)."""
    q14 = dataclasses.replace(cfg, grid_fee=dataclasses.replace(cfg.grid_fee, active_quarters=(1, 4)))
    for month in (4, 5, 6, 7, 8, 9):
        assert set(window_index(np.arange(24), month, q14)) == {WINDOWS.index("standard")}
        assert q14.grid_fee.window_for(12, month) == "standard"
    for month in (1, 2, 3, 10, 11, 12):
        assert set(window_index(np.arange(24), month, q14)) == {0, 1, 2}


def test_observation_window_one_hot_is_standard_in_inactive_quarters(cfg: HouseholdConfig) -> None:
    cfg = dataclasses.replace(cfg, grid_fee=dataclasses.replace(cfg.grid_fee, active_quarters=(1, 4)))
    ts = pd.date_range("2024-07-01", periods=48, freq="h", tz="Europe/Berlin").tz_convert("UTC")
    data = pd.DataFrame({"ts_utc": ts, "ts_local": ts.tz_convert("Europe/Berlin"), "price_eur_kwh": 0.1,
                         "temp_c": 20.0, "pv_kw": 0.0, "load_kw": 0.5})  # fmt: skip
    env = FlexHomeEnv(data=data, split="all", config=cfg)
    obs, _ = env.reset(seed=0, options={"date": "2024-07-01", "soc": 0.5})
    for _ in range(24):
        assert list(obs[OBS_WINDOW : OBS_WINDOW + 3]) == [0.0, 1.0, 0.0]
        obs, *_ = env.step(0)
    assert env.day_inputs()["buy_price"].to_numpy() == pytest.approx(1.19 * (0.1 + 0.06662 + 0.025 + 0.0757))
