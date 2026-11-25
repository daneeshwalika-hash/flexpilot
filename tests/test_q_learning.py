"""Tests for the tabular Q-learning agent (committed sample data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpilot.agents.q_learning import (
    N_STATES,
    Discretiser,
    QLearningAgent,
    QPolicy,
    decode_state,
    hour_block,
    load_q_policy,
    price_level,
    soc_bin,
    state_id,
    train,
)
from flexpilot.app_support import discover_policies, make_env, run_day
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import N_MODES
from flexpilot.eval.evaluate import evaluate


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_hourly(sample=True)


@pytest.fixture(scope="module")
def cfg() -> HouseholdConfig:
    return load_config()


@pytest.fixture
def env(sample: pd.DataFrame, cfg: HouseholdConfig) -> FlexHomeEnv:
    return FlexHomeEnv(data=sample, split="train", config=cfg)


# Update rule ------------------------------------------------------------------------
def test_update_hand_computed_example() -> None:
    agent = QLearningAgent(alpha=0.1, gamma=0.9)
    agent.q[0, 1] = 0.5
    agent.q[7, :] = [0.1, 0.8, 0.3, 0.0, -1.0]  # max Q(s') = 0.8
    agent.update(0, 1, 0.0, 7, terminated=False)
    # 0.5 + 0.1 * (0 + 0.9 * 0.8 - 0.5) = 0.522
    assert agent.q[0, 1] == pytest.approx(0.522)
    assert agent.visits[0, 1] == 1


def test_terminal_step_ignores_next_state() -> None:
    agent = QLearningAgent(alpha=0.1, gamma=0.9)
    agent.q[0, 1] = 0.5
    agent.q[7, :] = 100.0
    agent.update(0, 1, 1.0, 7, terminated=True)
    assert agent.q[0, 1] == pytest.approx(0.5 + 0.1 * (1.0 - 0.5))


# Discretiser ------------------------------------------------------------------------
def test_state_id_range_and_roundtrip() -> None:
    ids = {state_id(s, p, h, v) for s in range(10) for p in range(3) for h in range(6) for v in range(2)}
    assert ids == set(range(N_STATES)) and N_STATES == 360
    for sid in (0, 1, 2, 11, 12, 35, 36, 359):
        assert state_id(*decode_state(sid)) == sid
    with pytest.raises(ValueError):
        state_id(10, 0, 0, 0)


def test_discretiser_parts() -> None:
    assert soc_bin(0.10, 0.1, 0.95) == 0
    assert soc_bin(0.95, 0.1, 0.95) == 9
    assert soc_bin(0.5, 0.1, 0.95) == 4  # (0.4 / 0.85) * 10 = 4.7
    assert [price_level(p, 0.2, 0.4) for p in (0.1, 0.2, 0.3, 0.4, 0.5)] == [0, 0, 1, 2, 2]
    assert [hour_block(h) for h in (0, 3, 4, 11, 12, 23)] == [0, 0, 1, 2, 3, 5]


def test_discretiser_on_env_covers_all_parts(env: FlexHomeEnv) -> None:
    disc = Discretiser()
    seen: list[tuple[int, int, int, int]] = []
    for date in env.days:
        for soc in (env.battery.soc_min, env.battery.soc_max):
            env.reset(seed=0, options={"date": date.isoformat(), "soc": soc})
            for _ in range(24):
                sid = disc.encode(env)
                assert 0 <= sid < N_STATES
                seen.append(decode_state(sid))
                env.step(0)  # HOLD keeps the SoC
    parts = np.array(seen)
    assert set(parts[:, 0]) == {0, 9}
    assert set(parts[:, 1]) == {0, 1, 2}
    assert set(parts[:, 2]) == set(range(6))
    assert set(parts[:, 3]) == {0, 1}


# Acting -----------------------------------------------------------------------------
def test_greedy_act_is_deterministic_with_lowest_index_ties() -> None:
    agent = QLearningAgent(seed=1, epsilon_start=1.0)
    assert all(agent.act(5, greedy=True) == 0 for _ in range(20))  # all zeros -> action 0
    agent.q[5] = [0.0, 2.0, 2.0, 1.0, 2.0]
    assert all(agent.act(5, greedy=True) == 1 for _ in range(20))


def test_epsilon_schedule_reaches_end_at_80_percent() -> None:
    agent = QLearningAgent(n_episodes=1000)
    assert agent.epsilon_at(0) == pytest.approx(1.0)
    assert agent.epsilon_at(800) == pytest.approx(0.05)
    assert agent.epsilon_at(400) == pytest.approx(np.sqrt(0.05))
    assert agent.epsilon_at(999) == pytest.approx(0.05)


# Training ---------------------------------------------------------------------------
def test_same_seed_gives_identical_q_table(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    tables = []
    for _ in range(2):
        e = FlexHomeEnv(data=sample, split="train", config=cfg)
        agent = QLearningAgent(n_episodes=50, seed=7)
        train(e, agent, 50, env_seed=7)
        tables.append(agent.q.copy())
    np.testing.assert_array_equal(tables[0], tables[1])
    assert np.any(tables[0] != 0)


def test_training_200_episodes_runs(env: FlexHomeEnv, cfg: HouseholdConfig, sample: pd.DataFrame) -> None:
    agent = QLearningAgent(n_episodes=200, seed=0)
    calls: list[int] = []
    res = train(env, agent, 200, env_seed=0, eval_every=100, eval_fn=lambda a: 1.0,
                on_eval=lambda k, v: calls.append(k))  # fmt: skip
    assert calls == [100, 200] and [k for k, _ in res.curve] == [100, 200]
    assert agent.visits.sum() == 200 * 24
    assert np.isfinite(agent.q).all()
    assert 0.0 <= agent.unvisited_state_share() < 1.0
    # A QLearningAgent can be passed straight to evaluate().
    out = evaluate(agent, "train", n_days=2, data=sample, config=cfg)
    assert len(out) == 2 and out["battery_export_kwh"].abs().max() < 1e-9


# Persistence and viewer -------------------------------------------------------------
def test_save_load_roundtrip(tmp_path: Path) -> None:
    agent = QLearningAgent(seed=42)
    agent.q[3, 2] = 1.5
    agent.visits[3, 2] = 4
    path = agent.save(tmp_path / "q_table_seed42.npy")
    assert (tmp_path / "q_visits_seed42.npy").exists()
    loaded = QLearningAgent().load(path)
    np.testing.assert_array_equal(loaded.q, agent.q)
    np.testing.assert_array_equal(loaded.visits, agent.visits)
    assert loaded.q.shape == (N_STATES, N_MODES)


def test_discovery_finds_saved_q_table(tmp_path: Path, sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    QLearningAgent(seed=42).save(tmp_path / "q_table_seed42.npy")
    specs = discover_policies(tmp_path)
    assert "Q-learning (seed42)" in specs
    assert not any("visits" in k for k in specs)  # q_visits_*.npy is not offered as a policy
    policy = specs["Q-learning (seed42)"].factory(cfg)
    live_env = make_env(sample, "train", cfg)
    hist = run_day(live_env, policy, live_env.days[0], 0.5, seed=0)
    assert len(hist) == 24
    assert isinstance(load_q_policy(tmp_path / "q_table_seed42.npy"), QPolicy)
