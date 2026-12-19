"""Tests for the live-viewer support code (committed sample data, no Streamlit, no models)."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpilot.app_support import (
    IDLE,
    RANDOM,
    IdlePolicy,
    LiveEpisode,
    RandomPolicy,
    action_label,
    combined_history,
    day_profile,
    discover_policies,
    episode_summary,
    largest_spread_day,
    make_env,
    mode_labels,
    price_levels,
    run_day,
    savings,
)
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.splits import load_hourly, split_days
from flexpilot.env.flex_home_env import STEPS_PER_EPISODE
from flexpilot.env.flows import energy_flows

DATE = dt.date(2024, 1, 10)


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_hourly(sample=True)


@pytest.fixture(scope="module")
def cfg() -> HouseholdConfig:
    return load_config()


def test_discovery_without_models(tmp_path: Path) -> None:
    specs = discover_policies(tmp_path)
    assert list(specs)[:2] == [RANDOM, IDLE]
    assert not any(k.startswith(("PPO", "Q-learning")) for k in specs)


def test_discovery_finds_rule_baselines_and_lp(tmp_path: Path, sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    specs = discover_policies(tmp_path)
    assert list(specs) == [RANDOM, IDLE, "SelfConsumption", "PriceThreshold", "LP optimum"]
    for name in ("SelfConsumption", "PriceThreshold", "LP optimum"):
        hist = run_day(make_env(sample, "train", cfg), specs[name].factory(cfg), DATE, 0.5, seed=0)
        assert len(hist) == 24
    # The viewer replays the LP schedule exactly (continuous energies, no clipping).
    lp_policy = specs["LP optimum"].factory(cfg)
    hist = run_day(make_env(sample, "train", cfg), lp_policy, DATE, 0.5, seed=0)
    assert not hist["clipped"].any() and (hist["action"] == -1).all()
    assert hist["cum_cost_eur"].iloc[-1] == pytest.approx(lp_policy.result.cost_eur, abs=1e-6)


def test_discovery_finds_q_table_and_ppo_files(tmp_path: Path) -> None:
    np.save(tmp_path / "q_table_v1.npy", np.zeros((2, 5)))
    (tmp_path / "ppo_run1").mkdir()
    (tmp_path / "ppo_run1" / "best_model.zip").write_bytes(b"")
    specs = discover_policies(tmp_path)
    assert "PPO (run1)" in specs  # discovered from the file; loaded only when played
    assert "Q-learning (v1)" in specs  # via flexpilot.agents.q_learning.load_q_policy


@pytest.mark.parametrize("policy", [RandomPolicy(), IdlePolicy()], ids=["random", "idle"])
def test_full_day_has_24_rows_and_cumulative_cost_matches_env(
    sample: pd.DataFrame, cfg: HouseholdConfig, policy: RandomPolicy | IdlePolicy
) -> None:
    env = make_env(sample, "train", cfg)
    hist = run_day(env, policy, DATE, soc=0.5, seed=3)
    assert len(hist) == STEPS_PER_EPISODE
    assert list(hist["hour"]) == list(range(24))
    np.testing.assert_allclose(hist["cum_cost_eur"], hist["cost_eur"].cumsum(), rtol=1e-12)
    env_hist = env.episode_history()
    assert hist["cum_cost_eur"].iloc[-1] == pytest.approx(env_hist["cost_eur"].sum(), rel=1e-12)
    pd.testing.assert_series_equal(hist["cost_eur"], env_hist["cost_eur"])


def test_idle_never_moves_battery(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    hist = run_day(make_env(sample, "train", cfg), IdlePolicy(), DATE, soc=0.4, seed=0)
    assert (hist["battery_grid_kwh"] == 0).all() and (hist["soc"] == 0.4).all()


def test_live_episode_step_by_step_and_seeded(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    ep = LiveEpisode(make_env(sample, "train", cfg), RandomPolicy(), DATE, 0.5, seed=11)
    assert ep.hours_played == 0 and ep.cost == 0.0 and ep.soc == 0.5
    first = ep.step()
    assert first is not None and ep.hours_played == 1 and ep.cost == first["cost_eur"]
    while ep.step() is not None:
        pass
    assert ep.done and ep.step() is None and ep.hours_played == 24
    again = run_day(make_env(sample, "train", cfg), RandomPolicy(), DATE, 0.5, seed=11)
    pd.testing.assert_frame_equal(ep.history(), again)


def test_forecast_noise_override(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    assert make_env(sample, "train", cfg, forecast_noise=0.0).cfg.forecast_noise == 0.0
    assert make_env(sample, "train", cfg).cfg.forecast_noise == cfg.forecast_noise


def test_energy_flows_match_env_import_export(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    hist = run_day(make_env(sample, "train", cfg), RandomPolicy(), DATE, 0.5, seed=5)
    for r in hist.to_dict("records"):
        f = energy_flows(r["pv_kw"], r["load_kw"], r["battery_grid_kwh"])
        assert all(v >= 0 for v in f.values())
        assert f["grid_house"] + f["grid_battery"] == pytest.approx(r["import_kwh"], abs=1e-6)
        assert f["pv_grid"] + f["battery_grid"] == pytest.approx(r["export_kwh"], abs=1e-6)
        assert f["pv_house"] + f["grid_house"] + f["battery_house"] == pytest.approx(r["load_kw"], abs=1e-6)


def test_energy_flows_cases() -> None:
    f = energy_flows(pv=6.0, load=1.0, battery_grid_kwh=2.0)  # PV surplus charges battery, rest exported
    assert (f["pv_house"], f["pv_battery"], f["pv_grid"], f["grid_battery"]) == (1.0, 2.0, 3.0, 0.0)
    f = energy_flows(pv=0.0, load=1.0, battery_grid_kwh=-2.5)  # night discharge, surplus exported
    assert (f["battery_house"], f["battery_grid"], f["grid_house"]) == (1.0, 1.5, 0.0)
    f = energy_flows(pv=0.0, load=1.0, battery_grid_kwh=5.0)  # grid charging
    assert (f["grid_house"], f["grid_battery"]) == (1.0, 5.0)
    assert action_label("GRID_FULL", 5.0) == "Grid charge 5 kWh · charging 5.0 kWh"
    assert action_label("GRID_HALF", 2.5) == "Grid charge 2.5 kWh · charging 2.5 kWh"
    assert action_label("AUTO", -0.4) == "Auto (self-consumption) · discharging 0.4 kWh"
    assert action_label("SAVE_PV", 0.0) == "Save PV · battery idle"
    assert action_label("HOLD", 0.0) == "Hold"
    assert mode_labels(10.0)["GRID_HALF"] == "Grid charge 5 kWh"


def test_day_profile_and_levels(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    prof = day_profile(sample, DATE, cfg)
    hist = run_day(make_env(sample, "train", cfg), IdlePolicy(), DATE, 0.5, seed=0)
    np.testing.assert_allclose(prof["buy_price"], hist["buy_price"], rtol=1e-12)
    np.testing.assert_allclose(prof["pv_kw"], hist["pv_kw"], rtol=1e-12)
    assert set(prof["window"]) == {"low", "standard", "high"}  # January: Modul 3 active
    levels = price_levels(prof)
    assert len(levels) == 24 and set(levels) <= {"negative", "cheap", "normal", "expensive"}
    assert all((lv == "negative") == (da < 0) for lv, da in zip(levels, prof["day_ahead_eur_kwh"], strict=True))
    with pytest.raises(ValueError):
        day_profile(sample, dt.date(1999, 1, 1), cfg)


def test_largest_spread_day(sample: pd.DataFrame) -> None:
    days = split_days(sample, "train")
    best = largest_spread_day(sample, days)
    price = sample.groupby(sample["ts_local"].dt.date)["price_eur_kwh"]
    spread = (price.max() - price.min()).loc[days]
    assert spread[best] == spread.max()


def test_summary_savings_and_csv(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    hs = run_day(make_env(sample, "train", cfg), RandomPolicy(), DATE, 0.5, seed=1)
    hc = run_day(make_env(sample, "train", cfg), IdlePolicy(), DATE, 0.5, seed=1)
    s = episode_summary(hs, cfg.battery.capacity_kwh)
    assert s["cost_eur"] == pytest.approx(hs["cost_eur"].sum())
    assert s["cycles"] >= 0 and episode_summary(hc, cfg.battery.capacity_kwh)["cycles"] == 0
    assert episode_summary(pd.DataFrame(), 10.0)["cost_eur"] == 0.0
    assert savings(2.0, 3.0) == pytest.approx((1.0, 100 / 3))
    assert math.isnan(savings(1.0, 0.0)[1])
    both = combined_history({"A": hs, "B": hc})
    assert len(both) == 48 and both.columns[0] == "policy"


@pytest.mark.parametrize("layer", ["A", "B"])
def test_net_cost_card_equals_evaluate_strategy_net_cost(layer: str) -> None:
    """The viewer's "Net cost" card (LiveEpisode.net_cost after 24 h) is the per-day net cost of evaluate_strategy."""
    from flexpilot.baselines.ev_rules import EVSmartPVDayPlanPolicy
    from flexpilot.baselines.rules import SelfConsumptionPolicy
    from flexpilot.config import DEFAULT_CONFIG_PATH, load_config
    from flexpilot.data.splits import load_hourly
    from flexpilot.eval.evaluate import evaluate_strategy

    cfg = load_config(DEFAULT_CONFIG_PATH.with_name("household_layer_b.yaml") if layer == "B" else DEFAULT_CONFIG_PATH)
    name, cls = ("EV_SmartPV_dayplan", EVSmartPVDayPlanPolicy) if layer == "B" else ("SelfConsumption", SelfConsumptionPolicy)
    data = load_hourly(sample=True)
    env = make_env(data, "train", cfg)
    day = env.days[2]
    ep = LiveEpisode(env, discover_policies(layer=layer)[name].factory(cfg), day, 0.5, 0)  # as the viewer builds it
    while not ep.done:
        ep.step()
    per_day: list[pd.DataFrame] = []
    evaluate_strategy(name, [cls(cfg)], make_env(data, "train", cfg), 0.5, script="test", record=False, per_day_out=per_day)
    expected = per_day[0].set_index("date").loc[day.isoformat(), "net_cost_eur"]
    assert ep.net_cost == pytest.approx(expected, abs=1e-9)
    assert ep.cost == pytest.approx(sum(r["cost_eur"] for r in ep.rows))  # "bill only" line: the plain bill
