"""Tests for the evaluation helpers (synthetic hours and the committed sample data)."""

from __future__ import annotations

import pandas as pd
import pytest

from flexpilot.baselines.rules import SelfConsumptionPolicy
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate, evaluate_with_hours, grid_charge_by_hour, grid_charge_stats


@pytest.fixture(scope="module")
def cfg() -> HouseholdConfig:
    return load_config()


def test_grid_charge_stats_counts_only_real_grid_charging(cfg: HouseholdConfig) -> None:
    # §14a Modul 3 (tariff v2): NT 10-13 h, HT 17-21 h, ST otherwise.
    hourly = pd.DataFrame(
        {
            "date": ["2024-01-05"] * 4,
            "hour": [11, 12, 3, 18],
            "mode": ["GRID_FULL", "GRID_FULL", "GRID_HALF", "GRID_HALF"],
            "pv_kw": [0.0, 0.0, 4.0, 0.0],
            "load_kw": [0.5, 0.5, 1.0, 1.0],
            # NT: 2 kWh from the grid | NT: clipped to 0 at full SoC | ST: PV surplus only | HT: 1 kWh from grid
            "battery_grid_kwh": [2.0, 0.0, 2.0, 1.0],
        }
    )
    stats = grid_charge_stats(hourly, cfg)
    assert stats["grid_charge_kwh_day"] == pytest.approx(3.0)
    assert stats["grid_charge_share_all"] == pytest.approx(2 / 4)
    assert (stats["hours_NT"], stats["hours_ST"], stats["hours_HT"]) == (2, 1, 1)
    assert stats["grid_charge_share_NT"] == pytest.approx(0.5)
    assert stats["grid_charge_share_ST"] == 0.0
    assert stats["grid_charge_share_HT"] == 1.0


def test_grid_charge_stats_partial_pv_counts_only_the_grid_part(cfg: HouseholdConfig) -> None:
    hourly = pd.DataFrame({"date": ["2024-01-05", "2024-01-06"], "hour": [8, 8], "mode": ["GRID_FULL"] * 2,
                           "pv_kw": [2.0, 0.0], "load_kw": [1.0, 1.0], "battery_grid_kwh": [5.0, 0.0]})  # fmt: skip
    stats = grid_charge_stats(hourly, cfg)
    assert stats["grid_charge_kwh_day"] == pytest.approx((5.0 - 1.0) / 2)  # 1 kWh of the 5 is PV surplus
    assert stats["grid_charge_share_ST"] == pytest.approx(0.5)


def test_evaluate_with_hours_matches_evaluate(cfg: HouseholdConfig) -> None:
    env = FlexHomeEnv(data=load_hourly(sample=True), split="train", config=cfg)
    per_day, hourly = evaluate_with_hours(SelfConsumptionPolicy(cfg), env)
    pd.testing.assert_frame_equal(per_day, evaluate(SelfConsumptionPolicy(cfg), env=env))
    assert len(hourly) == 24 * len(env.days)
    stats = grid_charge_stats(hourly, cfg)
    assert stats["grid_charge_kwh_day"] == 0.0  # self-consumption never charges from the grid
    assert stats["hours_NT"] + stats["hours_ST"] + stats["hours_HT"] == len(hourly)


def test_grid_charge_by_hour_sums_to_the_table_number(cfg: HouseholdConfig) -> None:
    """The histogram and the tables use one definition: the hourly profile sums to grid_charge_kwh_day."""
    hourly = pd.DataFrame({"date": ["2025-01-10"] * 3 + ["2025-01-11"] * 3, "hour": [1, 12, 23, 1, 12, 23],
                           "pv_kw": [0.0, 3.0, 0.0, 0.0, 0.0, 0.0], "load_kw": [0.5, 1.0, 0.5, 0.5, 0.5, 0.5],
                           "battery_grid_kwh": [2.0, 4.0, 0.0, 2.0, 0.0, -1.0]})  # fmt: skip
    by_hour = grid_charge_by_hour(hourly)
    assert by_hour.shape == (24,)
    assert by_hour.sum() == pytest.approx(grid_charge_stats(hourly, cfg)["grid_charge_kwh_day"])
    assert by_hour[1] == pytest.approx(2.0) and by_hour[12] == pytest.approx(1.0)  # 4 kWh charge, 2 kWh PV surplus, 1 day of 2


@pytest.mark.parametrize("layer", ["A", "B"])
def test_strongest_rule_has_gap_one_and_lp_zero(layer: str) -> None:
    """gap = (agent - LP) / (strongest rule - LP): SelfConsumption (A) / EV_SmartPV_dayplan (B) = 1.0, LP = 0.0."""
    from flexpilot.baselines.ev_rules import EVSmartPVDayPlanPolicy
    from flexpilot.baselines.lp_optimum import LPOptimumPolicy
    from flexpilot.brain import STRONGEST_RULE
    from flexpilot.config import DEFAULT_CONFIG_PATH
    from flexpilot.eval.evaluate import LP_NAME, evaluate_strategy

    cfg = load_config(DEFAULT_CONFIG_PATH.with_name("household_layer_b.yaml") if layer == "B" else DEFAULT_CONFIG_PATH)
    env = FlexHomeEnv(data=load_hourly(sample=True), split="train", config=cfg)
    rule_cls = EVSmartPVDayPlanPolicy if layer == "B" else SelfConsumptionPolicy
    rule = evaluate_strategy(STRONGEST_RULE[layer], [rule_cls(cfg)], env, 0.5, script="test", record=False)
    lp = evaluate_strategy(LP_NAME, [LPOptimumPolicy(cfg)], env, 0.5, script="test", record=False)
    assert rule["train"]["metrics"]["opt_gap"] == pytest.approx(1.0, abs=1e-12)
    assert lp["train"]["metrics"]["opt_gap"] == pytest.approx(0.0, abs=1e-12)
    assert rule["train"]["metrics"]["reference"] == STRONGEST_RULE[layer]
