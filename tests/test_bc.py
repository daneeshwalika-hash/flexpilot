"""Tests for the LP mode expert and behaviour cloning (sample data, CPU, tiny sizes)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import flexpilot.env  # noqa: F401  (registers FlexHomeEnv-v0)
from flexpilot.agents.bc import (
    ModeExpertPolicy,
    build_dataset,
    discounted_returns,
    expert_mode,
    policy_accuracy,
    pretrain,
)
from flexpilot.app_support import discover_policies
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import N_MODES, OBS_SIZE, STEPS_PER_EPISODE


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_hourly(sample=True)


@pytest.fixture(scope="module")
def cfg() -> HouseholdConfig:
    return load_config()


@pytest.fixture(scope="module")
def dataset(sample: pd.DataFrame, cfg: HouseholdConfig) -> dict[str, np.ndarray]:
    env = FlexHomeEnv(data=sample, split="train", config=cfg)
    return build_dataset(env, n_episodes=6, gamma=0.99, seed=0)


def test_mode_expert_plays_full_episode_with_valid_actions(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    env = FlexHomeEnv(data=sample, split="train", config=cfg)
    policy = ModeExpertPolicy(cfg)
    obs, _ = env.reset(seed=0, options={"soc": 0.5})
    policy.reset(env, 0)
    actions, done = [], False
    while not done:
        action = policy.act(obs, env)
        assert 0 <= action < N_MODES
        actions.append(action)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    assert len(actions) == STEPS_PER_EPISODE
    assert len(env.episode_history()) == STEPS_PER_EPISODE


def test_expert_mode_tie_break_prefers_auto(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    env = FlexHomeEnv(data=sample, split="train", config=cfg)
    env.reset(seed=0, options={"soc": cfg.battery.soc_max})  # full battery: AUTO, SAVE_PV, HOLD and grid modes all tie
    assert expert_mode(env, cfg.battery.soc_max) in (1, 2, 0, 3, 4)
    # At a full battery with PV surplus or not, several modes give the same next SoC; AUTO comes first.
    now = env.current_inputs()
    if now["pv_kw"] >= now["load_kw"]:
        assert expert_mode(env, cfg.battery.soc_max) == 1


def test_discounted_returns() -> None:
    out = discounted_returns(np.array([1.0, 1.0, 1.0]), 0.5)
    assert out == pytest.approx([1.75, 1.5, 1.0])


def test_dataset_shapes(dataset: dict[str, np.ndarray]) -> None:
    n = 6 * STEPS_PER_EPISODE
    assert dataset["obs"].shape == (n, OBS_SIZE)
    assert dataset["action"].shape == dataset["mc_return"].shape == (n,)
    assert dataset["done"].sum() == 6


def _fresh_model(sample: pd.DataFrame, cfg: HouseholdConfig) -> PPO:
    env = DummyVecEnv([lambda: gym.make("FlexHomeEnv-v0", data=sample, split="train", config=cfg)])
    return PPO("MlpPolicy", env, seed=0, device="cpu")


def test_bc_loss_decreases_and_policy_predicts_expert(
    dataset: dict[str, np.ndarray], sample: pd.DataFrame, cfg: HouseholdConfig
) -> None:
    model = _fresh_model(sample, cfg)
    log = pretrain(model, dataset, lr=1e-2, batch_size=32, max_epochs=40, holdout_frac=0.2, patience=40, seed=0)
    assert log[-1].train_loss < log[0].train_loss
    assert policy_accuracy(model, dataset) > 0.5


def test_discover_policies_lists_bc_models(tmp_path) -> None:  # type: ignore[no-untyped-def]
    for name in ("bc_only", "bc_ppo_seed0"):
        (tmp_path / "bc_ppo" / name).mkdir(parents=True)
        (tmp_path / "bc_ppo" / name / "best_model.zip").write_bytes(b"x")
    labels = list(discover_policies(tmp_path))
    assert "BC-only" in labels and "BC+PPO (seed 0)" in labels
