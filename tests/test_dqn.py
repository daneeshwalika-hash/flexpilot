"""Tests for DQN (Stable-Baselines3, CPU) on the committed sample data: Layer A (Discrete(5)) and Layer B (Discrete(15))."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from stable_baselines3 import DQN

from flexpilot.agents.dqn import (
    DQNPolicy,
    DQNTrainResult,
    load_dqn_config,
    make_train_env,
    model_dir,
    run_name,
    train_dqn,
)
from flexpilot.agents.shield import shielded
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import run_episode

LAYER_B = PROJECT_ROOT / "configs" / "household_layer_b.yaml"
SMOKE: dict[str, Any] = {"total_timesteps": 500, "learning_starts": 100, "buffer_size": 1_000, "batch_size": 32,
                         "n_envs": 2, "eval_every_steps": 250, "n_val_days": 3, "target_update_interval": 100}  # fmt: skip


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_hourly(sample=True)


@pytest.fixture(scope="module", params=["A", "B"])
def layer(request: pytest.FixtureRequest) -> tuple[str, HouseholdConfig, dict[str, Any]]:
    path = LAYER_B if request.param == "B" else None
    cfg = load_config(path) if path else load_config()
    return request.param, cfg, load_dqn_config(path) if path else load_dqn_config()


def test_config_section_has_the_specified_values() -> None:
    d = load_dqn_config()
    assert d["policy"] == "MlpPolicy" and d["net_arch"] == [256, 256] and d["device"] == "cpu"
    assert (d["learning_rate"], d["buffer_size"], d["learning_starts"], d["batch_size"]) == (1e-4, 200_000, 10_000, 256)
    assert (d["train_freq"], d["gradient_steps"], d["target_update_interval"]) == (4, 1, 2_000)
    assert (d["exploration_fraction"], d["exploration_initial_eps"], d["exploration_final_eps"]) == (0.3, 1.0, 0.05)
    assert d["total_timesteps"] == 500_000 and d["n_envs"] == 4 and d["seeds"] == [0, 1, 2]
    assert load_dqn_config(LAYER_B) == d  # Layer B inherits the section via base:


def test_dqn_builds_with_the_right_action_space(sample: pd.DataFrame, layer: tuple[str, HouseholdConfig, dict[str, Any]]) -> None:
    name, cfg, d = layer
    env = make_train_env(2, 0, sample, cfg, "dummy")
    try:
        assert env.action_space.n == (5 if name == "A" else 15)  # type: ignore[attr-defined]
        model = DQN(d["policy"], env, device="cpu", policy_kwargs={"net_arch": d["net_arch"]})
        assert model.q_net.q_net[0].in_features == env.observation_space.shape[0]  # type: ignore[index]
        assert model.q_net.q_net[-1].out_features == env.action_space.n  # type: ignore[attr-defined]
    finally:
        env.close()


@pytest.fixture(scope="module")
def trained(
    tmp_path_factory: pytest.TempPathFactory, sample: pd.DataFrame, layer: tuple[str, HouseholdConfig, dict[str, Any]]
) -> tuple[DQNTrainResult, HouseholdConfig, Path]:
    """One 500-step smoke run per layer, saved like the real script does."""
    _, cfg, d = layer
    root = tmp_path_factory.mktemp("models")
    res = train_dqn(3, d, data=sample, config=cfg, out_dir=model_dir(cfg, 3, root), tensorboard_dir=None, val_split="train",
                    use_mlflow=False, overrides=SMOKE)  # fmt: skip
    return res, cfg, root


def test_smoke_train_runs_on_cpu_and_saves(trained: tuple[DQNTrainResult, HouseholdConfig, Path]) -> None:
    res, cfg, root = trained
    out = model_dir(cfg, 3, root)
    assert out.name == run_name(cfg, 3) and out.parent.name == f"dqn_layer_{res.layer.lower()}"
    assert res.num_timesteps >= 500 and res.steps_per_second > 0
    assert res.hyperparameters["device"] == "cpu" and res.hyperparameters["n_actions"] == (5 if res.layer == "A" else 15)
    for fname in ("best_model.zip", "final_model.zip", "train_info.json"):
        assert (out / fname).exists()
    assert [step for step, _ in res.curve] == [250, 500]


def test_saved_model_reloads_and_predicts_valid_actions(
    trained: tuple[DQNTrainResult, HouseholdConfig, Path], sample: pd.DataFrame
) -> None:
    res, cfg, _ = trained
    model = DQN.load(res.best_model_path, device="cpu")
    assert model.action_space.n == (5 if res.layer == "A" else 15)  # type: ignore[attr-defined]
    env = FlexHomeEnv(data=sample, split="train", config=cfg)
    obs, _ = env.reset(seed=0)
    action, _ = model.predict(obs, deterministic=True)
    assert 0 <= int(action) < model.action_space.n  # type: ignore[attr-defined]
    policy = DQNPolicy(res.best_model_path)
    policy.reset(env, 0)
    act = policy.act(obs, env)
    if res.layer == "A":
        assert isinstance(act, int) and env.action_space.contains(act)
    else:
        assert env.action_space.contains(np.asarray(act))  # [battery, EV]


def test_policy_plays_a_full_day_also_with_the_shield(trained: tuple[DQNTrainResult, HouseholdConfig, Path], sample: pd.DataFrame) -> None:
    res, cfg, _ = trained
    env = FlexHomeEnv(data=sample, split="train", config=cfg)
    date = env.days[0].isoformat()
    hist = run_episode(env, DQNPolicy(res.best_model_path), date, 0.5)
    assert len(hist) == 24
    if res.layer == "B":
        hist_s = run_episode(env, shielded(DQNPolicy(res.best_model_path), cfg), date, 0.5)
        assert len(hist_s) == 24
