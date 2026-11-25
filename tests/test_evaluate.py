"""Tests for the evaluation helpers (synthetic hours and the committed sample data)."""

from __future__ import annotations

import pandas as pd
import pytest

from flexpilot.baselines.rules import SelfConsumptionPolicy
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate, evaluate_with_hours, grid_charge_stats


@pytest.fixture(scope="module")
def cfg() -> HouseholdConfig:
    return load_config()


def test_grid_charge_stats_counts_only_real_grid_charging(cfg: HouseholdConfig) -> None:
    # January: §14a Modul 3 active (NT 01-05 h, HT 09-11 h and 17-20 h, ST otherwise).
    hourly = pd.DataFrame(
        {
            "date": ["2024-01-05"] * 4,
            "hour": [2, 3, 12, 18],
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
    hourly = pd.DataFrame({"date": ["2024-01-05", "2024-01-06"], "hour": [12, 12], "mode": ["GRID_FULL"] * 2,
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
