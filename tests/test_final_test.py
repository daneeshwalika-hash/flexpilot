"""Tests for evaluate_strategy(per_day_out=...) and the pure helpers of scripts/final_test.py (no test-split access)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from flexpilot.baselines.rules import IdlePolicy, SelfConsumptionPolicy
from flexpilot.config import load_config
from flexpilot.data.splits import PROCESSED_PATH, load_hourly, split_days
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate, evaluate_strategy

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "final_test.py"
needs_data = pytest.mark.skipif(
    not PROCESSED_PATH.exists(), reason="needs full data/processed/hourly_2024_2026.parquet (git-ignored, local only)"
)


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("final_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up in sys.modules
    spec.loader.exec_module(module)
    return module


def _env() -> FlexHomeEnv:
    return FlexHomeEnv(data=load_hourly(sample=True), split="train", config=load_config())


def test_per_day_out_is_optional_and_changes_nothing() -> None:
    env = _env()
    cfg = env.cfg
    policies = [IdlePolicy(cfg), SelfConsumptionPolicy(cfg)]
    plain = evaluate_strategy("two", policies, env, 0.5, seeds=[1, 2], script="test", record=False)
    collected: list[pd.DataFrame] = []
    with_out = evaluate_strategy("two", policies, env, 0.5, seeds=[1, 2], script="test", record=False,
                                 per_day_out=collected)  # fmt: skip
    assert plain["train"]["metrics"] == with_out["train"]["metrics"]
    assert plain["train"]["per_seed"] == with_out["train"]["per_seed"]
    assert len(collected) == 2  # one table per policy, in order
    for table, policy in zip(collected, policies, strict=True):
        expected = evaluate(policy, env=env, start_soc=0.5)
        pd.testing.assert_frame_equal(table.reset_index(drop=True), expected.reset_index(drop=True))
    collected[0].loc[0, "net_cost_eur"] = 1e9  # a copy: changing it does not touch the cached reference results
    again = evaluate_strategy("two", policies, env, 0.5, seeds=[1, 2], script="test", record=False)
    assert again["train"]["metrics"] == plain["train"]["metrics"]


def _table(costs: list[float], cycles: float = 0.5) -> pd.DataFrame:
    return pd.DataFrame({"date": [f"2026-01-0{i + 1}" for i in range(len(costs))], "net_cost_eur": costs,
                         "equivalent_full_cycles": [cycles] * len(costs)})  # fmt: skip


def test_day_costs_and_summary() -> None:
    m = load_script()
    seeds = [_table([1.0, 3.0]), _table([2.0, 4.0], cycles=1.0)]
    assert m.day_costs(seeds).tolist() == [1.5, 3.5]
    e = m.Entry("agent", "BC+PPO", [None, None], [0, 1], per_day=seeds)
    s = m.summarise(e, rule_cost=4.0, lp_cost=2.0)
    assert s["eur_day"] == pytest.approx(2.5)
    assert s["eur_day_std"] == pytest.approx(np.std([2.0, 3.0], ddof=1))
    assert s["eur_year"] == pytest.approx(2.5 * 365)
    assert s["savings_pct"] == pytest.approx(37.5)
    assert s["savings_eur_year"] == pytest.approx(1.5 * 365)
    assert s["opt_gap"] == pytest.approx(0.25)
    assert s["cycles_day"] == pytest.approx(0.75)
    assert "misses" not in s
    single = m.summarise(m.Entry("rule", "rule", [None], [None], per_day=[_table([4.0, 4.0])]), 4.0, 2.0)
    assert single["eur_day_std"] is None and single["opt_gap"] == pytest.approx(1.0)


def test_summary_ev_misses_and_table() -> None:
    m = load_script()
    t = _table([2.0, 2.0]).assign(ev_departures_below_target=[0.0, 1.0], ev_departures=[1.0, 1.0],
                                  ev_shield_overrides=[2.0, 0.0])  # fmt: skip
    s = m.summarise(m.Entry("x+Shield", "BC+PPO", [None], [0], per_day=[t]), 3.0, 1.0)
    assert (s["misses"], s["departures"], s["shield_hours"]) == (1.0, 2.0, 2.0)
    md = m.layer_table([s], "EV_SmartPV_dayplan", {"x+Shield": 2.5}, ev=True)
    assert "| x+Shield | 1 | 2.000 |" in md and "1.0 / 2 |" in md and "| 2.500 | -0.500 |" in md


def test_final_needs_explicit_flag() -> None:
    m = load_script()
    with pytest.raises(SystemExit):
        argv, sys.argv = sys.argv, ["final_test.py"]
        try:
            m.main()  # neither --final nor --dry-run
        finally:
            sys.argv = argv


@needs_data
def test_dry_run_env_uses_three_validation_days_only() -> None:
    m = load_script()
    data = load_hourly()
    env = m.make_env(data, load_config(), dry_run=True)
    assert env.days == split_days(data, "val")[: m.DRY_RUN_DAYS]
    assert env.split == "all"  # single view, never the test split


def test_savings_sign_with_negative_costs_and_undefined_gap() -> None:
    m = load_script()
    worse = m.summarise(m.Entry("idle", "rule", [None], [None], per_day=[_table([-0.5, -0.5])]), -2.0, -2.0)
    assert worse["savings_pct"] == pytest.approx(-75.0)  # costs more than the (negative-cost) rule -> negative savings
    assert worse["savings_eur_year"] == pytest.approx(-1.5 * 365)
    assert np.isnan(worse["opt_gap"])  # rule == LP: no headroom, gap undefined
    zero = m.summarise(m.Entry("x", "rule", [None], [None], per_day=[_table([1.0, 1.0])]), 0.0, -1.0)
    assert np.isnan(zero["savings_pct"]) and zero["opt_gap"] == pytest.approx(2.0)
    md = m.layer_table([worse], "SelfConsumption", {}, ev=False)
    assert "| -75.0 % | -548 | n/a |" in md


def test_x_range_contains_zero_and_negative_values() -> None:
    m = load_script()
    left, right, text_x = m.x_range([-1.5, -0.3, float("nan")])
    assert left < -1.5 and right > 0 and 0 <= text_x < right
    left, right, text_x = m.x_range([0.5, 2.0])
    assert left == 0.0 and 2.0 < text_x < right
