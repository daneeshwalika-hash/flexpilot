"""Tests for the learning-curve analysis (aggregation and reward-to-cost conversion)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from flexpilot.analysis.learning_curves import CURVE_COLUMNS, aggregate, first_step_below, reward_to_cost
from flexpilot.baselines.rules import SelfConsumptionPolicy
from flexpilot.config import load_config
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate, run_episode


def _row(seed: int, step: int, cost: float) -> dict[str, object]:
    return {"layer": "A", "algo": "PPO", "seed": seed, "env_steps": step, "cost_eur_per_day": cost}


def test_aggregate_interpolates_different_step_grids() -> None:
    # seed 0 evaluated at 0/100/200, seed 1 at 0/200 (value at 100 = linear interpolation = 4.0)
    df = pd.DataFrame(
        [_row(0, 0, 1.0), _row(0, 100, 2.0), _row(0, 200, 3.0), _row(1, 0, 3.0), _row(1, 200, 5.0)],
        columns=CURVE_COLUMNS,
    )
    agg = aggregate(df).set_index("env_steps")
    assert list(agg.index) == [0, 100, 200]
    assert np.allclose(agg["mean"], [2.0, 3.0, 4.0])  # step 100: (2.0 + 4.0) / 2
    assert np.allclose(agg["std"], [np.std([1, 3], ddof=1), np.std([2, 4], ddof=1), np.std([3, 5], ddof=1)])
    assert (agg["n_seeds"] == 2).all()
    assert first_step_below(aggregate(df), "A", "PPO", 2.2) == 0
    assert first_step_below(aggregate(df), "A", "PPO", 1.0) is None


def test_reward_to_cost_matches_evaluate_strategy_definition() -> None:
    cfg = load_config()
    env = FlexHomeEnv(data=load_hourly(sample=True), split="train", config=cfg)
    day = env.days[0]
    policy = SelfConsumptionPolicy(cfg)
    hist = run_episode(env, policy, day.isoformat(), 0.5, 0)
    net_cost = evaluate(policy, env=env, dates=[day])["net_cost_eur"].iloc[0]  # what evaluate_strategy uses
    episode_return = float(hist["reward"].sum())  # what the EvalCallback logs per episode
    assert np.isclose(reward_to_cost([[episode_return]])[0], net_cost)
    assert np.allclose(reward_to_cost([[-1.0, -3.0], [-2.0, -2.0]]), [2.0, 2.0])
