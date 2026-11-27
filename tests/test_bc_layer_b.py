"""Tests for Layer B behaviour cloning: the (battery, EV) mode expert and BC on MultiDiscrete([5, 3])."""

from __future__ import annotations

import dataclasses

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import flexpilot.env  # noqa: F401  (registers FlexHomeEnv-v0)
from flexpilot.agents.bc import (
    TIE_BREAK_B,
    ModeExpertPolicy,
    build_dataset,
    expert_action_b,
    expert_mode,
    policy_accuracy,
    pretrain,
)
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import N_EV_MODES, N_MODES, OBS_SIZE_B, STEPS_PER_EPISODE, EVMode, Mode

# Layer A mode expert on the committed sample (4 episodes, seed 0), tariff netzebw_2026_v2 (regenerated 2026-11-27;
# the v1 numbers were measured before Layer B existed).
LAYER_A_EXPERT_ACTIONS = [
    1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 2, 1, 1, 1, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 3, 1, 1, 1, 2, 1, 1, 1, 1, 1, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2,
]  # fmt: skip
LAYER_A_EXPERT_RETURN_SUM = -19.729787826538086


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_hourly(sample=True)


@pytest.fixture(scope="module")
def cfg_a() -> HouseholdConfig:
    return load_config()


@pytest.fixture(scope="module")
def cfg_b() -> HouseholdConfig:
    return load_config(PROJECT_ROOT / "configs" / "household_layer_b.yaml")


@pytest.fixture(scope="module")
def dataset_b(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> dict[str, np.ndarray]:
    return build_dataset(FlexHomeEnv(data=sample, split="train", config=cfg_b), n_episodes=6, gamma=0.99, seed=0)


def test_layer_a_mode_expert_is_unchanged(sample: pd.DataFrame, cfg_a: HouseholdConfig) -> None:
    data = build_dataset(FlexHomeEnv(data=sample, split="train", config=cfg_a), n_episodes=4, gamma=0.99, seed=0)
    assert data["action"].tolist() == LAYER_A_EXPERT_ACTIONS
    assert float(data["mc_return"].sum()) == pytest.approx(LAYER_A_EXPERT_RETURN_SUM, abs=1e-4)


def test_layer_b_expert_plays_a_full_episode_with_valid_actions(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    env = FlexHomeEnv(data=sample, split="train", config=cfg_b)
    policy = ModeExpertPolicy(cfg_b)
    obs, _ = env.reset(
        seed=0, options={"soc": 0.5, "ev_soc": env.nominal_ev_soc(env.days[2])} | {"date": env.days[2].isoformat()}
    )
    policy.reset(env, 0)
    steps, done = 0, False
    while not done:
        action = policy.act(obs, env)
        assert action.shape == (2,) and 0 <= action[0] < N_MODES and 0 <= action[1] < N_EV_MODES
        obs, _, terminated, truncated, info = env.step(action)
        done, steps = terminated or truncated, steps + 1
        assert obs.shape == (OBS_SIZE_B,) and "ev_charge_kwh" in info
    assert steps == STEPS_PER_EPISODE


def test_layer_b_tie_break_prefers_ev_off_then_auto(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    assert TIE_BREAK_B[0] == (Mode.AUTO, EVMode.OFF) and TIE_BREAK_B[5][1] == EVMode.PV_ONLY
    env = FlexHomeEnv(data=sample, split="train", config=cfg_b)
    env.reset(
        seed=0, options={"soc": cfg_b.battery.soc_max, "ev_soc": cfg_b.ev.soc_max, "date": env.days[0].isoformat()}
    )
    # EV full: all EV modes give the same EV state -> OFF wins; the battery part follows the Layer A order and choice
    action = expert_action_b(env, cfg_b.battery.soc_max, cfg_b.ev.soc_max)
    assert action.tolist() == [expert_mode(env, cfg_b.battery.soc_max), int(EVMode.OFF)]


def test_layer_b_dataset_and_bc_on_multidiscrete(
    dataset_b: dict[str, np.ndarray], sample: pd.DataFrame, cfg_b: HouseholdConfig
) -> None:
    assert dataset_b["action"].shape == (6 * STEPS_PER_EPISODE, 2) and dataset_b["obs"].shape[1] == OBS_SIZE_B
    env = DummyVecEnv([lambda: gym.make("FlexHomeEnv-v0", data=sample, split="train", config=cfg_b)])
    model = PPO("MlpPolicy", env, seed=0, device="cpu")  # native MultiDiscrete([5, 3]) policy
    log = pretrain(model, dataset_b, lr=1e-2, batch_size=32, max_epochs=40, holdout_frac=0.2, patience=40, seed=0)
    assert log[-1].train_loss < log[0].train_loss  # BC loss (sum of the two cross-entropies) decreases
    assert policy_accuracy(model, dataset_b) > 0.5  # predicts the expert (battery AND EV mode) on > 50 %


def test_shielded_expert_dataset_stores_the_executed_action(sample: pd.DataFrame, cfg_b: HouseholdConfig) -> None:
    """With a huge shield margin the shield forces FAST whenever a departure is ahead: the dataset must contain the forced action."""
    strict = dataclasses.replace(cfg_b, ev=dataclasses.replace(cfg_b.ev, shield_margin_kwh=100.0))
    plain = build_dataset(FlexHomeEnv(data=sample, split="train", config=strict), 3, 0.99, 0)
    shielded_data = build_dataset(FlexHomeEnv(data=sample, split="train", config=strict), 3, 0.99, 0, shielded_expert=True)
    assert plain["action"].shape == shielded_data["action"].shape and shielded_data["action"].shape[1] == 2
    fast = int(EVMode.FAST)
    assert (shielded_data["action"][:, 1] == fast).sum() > (plain["action"][:, 1] == fast).sum()
    assert np.array_equal(plain["action"][:, 0] >= 0, shielded_data["action"][:, 0] >= 0)  # battery column still valid modes
