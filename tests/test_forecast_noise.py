"""Tests for the forecast-noise robustness analysis (uses the saved models; evaluation only)."""

from __future__ import annotations

import numpy as np
import pytest

from flexpilot.analysis.forecast_noise import (
    LAYERS,
    NOISE_SEEDS,
    make_policy,
    make_rule,
    noisy_env,
    optimality_gap,
    play,
    seeds_for,
)
from flexpilot.brain import optimality_gap as brain_gap
from flexpilot.config import load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import PROCESSED_PATH, load_hourly
from flexpilot.eval.evaluate import unseen_val_days

# Git-ignored, local only: the GitHub runner has neither the full processed data nor the trained models.
needs_data = pytest.mark.skipif(
    not PROCESSED_PATH.exists(), reason="needs full data/processed/hourly_2024_2026.parquet (git-ignored, local only)"
)
_MODELS = [p for spec in LAYERS.values() for a in spec.agents for p in a.paths]
needs_models = pytest.mark.skipif(
    not all(p.exists() for p in _MODELS), reason="needs the trained models in results/models/ (git-ignored, local only)"
)


def _setup(layer: str, level: float):  # type: ignore[no-untyped-def]
    spec = LAYERS[layer]
    cfg = load_config(PROJECT_ROOT / "configs" / spec.config)
    env = noisy_env(load_hourly(), "val", cfg, level)
    return spec, cfg, env, unseen_val_days(env)


def _bcppo_cost(layer: str, level: float, noise_seeds: tuple[int, ...]) -> float:
    spec, cfg, env, dates = _setup(layer, level)
    a = spec.agents[0]
    return float(np.mean([play(make_policy(a, p, cfg, spec.shield), env, dates, noise_seeds).cost.mean() for p in a.paths]))


@needs_data
@needs_models
@pytest.mark.parametrize(("layer", "official"), [("A", 0.375), ("B", 2.529)])
def test_training_noise_level_reproduces_official_numbers(layer: str, official: float) -> None:
    """The official val_unseen61 numbers were evaluated with the config's 10 % noise and reset seed 0."""
    assert _bcppo_cost(layer, 0.10, (0,)) == pytest.approx(official, abs=0.001)


@needs_data
@needs_models
def test_same_seed_same_result_and_noise_matters() -> None:
    a1 = _bcppo_cost("A", 0.25, (3,))
    assert a1 == _bcppo_cost("A", 0.25, (3,))
    assert a1 != _bcppo_cost("A", 0.25, (4,))
    assert a1 != _bcppo_cost("A", 0.0, (0,))


@needs_data
def test_rules_ignore_forecast_noise() -> None:
    for layer, rule in (("A", "SelfConsumption"), ("B", "EV_SmartPV_dayplan")):
        costs = []
        for level in (0.0, 0.25):
            spec, cfg, env, dates = _setup(layer, level)
            costs.append(play(make_rule(rule, cfg), env, dates[:10], (0,)).cost)
        assert costs[0].equals(costs[1])


@needs_data
def test_prices_are_never_noised_pv_and_load_are() -> None:
    _, _, e0, dates = _setup("A", 0.0)
    _, _, e1, _ = _setup("A", 0.25)
    o0, _ = e0.reset(seed=1, options={"date": dates[0].isoformat(), "soc": 0.5})
    o1, _ = e1.reset(seed=1, options={"date": dates[0].isoformat(), "soc": 0.5})
    assert np.array_equal(o0[:28], o1[:28])  # SoC, 24 buy prices, tariff window
    assert not np.array_equal(o0[28:], o1[28:])  # PV / load forecasts differ


def test_helpers() -> None:
    assert seeds_for(0.0) == (0,) and seeds_for(0.1) == NOISE_SEEDS
    assert optimality_gap(0.4, 0.3, 0.5) == pytest.approx(brain_gap(0.4, 0.3, 0.5)) == pytest.approx(0.5)
