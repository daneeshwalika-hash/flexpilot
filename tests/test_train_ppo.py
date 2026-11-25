"""Tests for PPO training (Stable-Baselines3, CPU) on the committed sample data."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
from gymnasium import spaces
from stable_baselines3 import PPO

from flexpilot.agents.train_ppo import FixedDaysEnv, PPOTrainResult, default_n_envs, model_dir, run_name, train_ppo
from flexpilot.app_support import SB3Policy, discover_policies, make_env, run_day
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import N_MODES, OBS_SIZE
from flexpilot.eval.evaluate import evaluate, fixed_val_days

N_VAL = 5


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_hourly(sample=True)


@pytest.fixture(scope="module")
def cfg() -> HouseholdConfig:
    return load_config()


@pytest.fixture(scope="module")
def trained(
    tmp_path_factory: pytest.TempPathFactory, sample: pd.DataFrame, cfg: HouseholdConfig
) -> tuple[PPOTrainResult, Path]:
    """One 2_000-step run (2 subprocess envs, small rollouts) saved like the real script does."""
    root = tmp_path_factory.mktemp("models")
    res = train_ppo(
        seed=7,
        total_timesteps=2_000,
        n_envs=2,
        data=sample,
        config=cfg,
        ent_coef=0.01,
        out_dir=model_dir(7, root, ent_coef=0.01),
        tensorboard_dir=root / "runs",
        eval_every_steps=1_000,
        val_split="train",  # the sample has no val days
        n_val_days=N_VAL,
        use_mlflow=False,
        ppo_kwargs={"n_steps": 256},
    )
    return res, root


def test_short_run_finishes_and_saves_models(trained: tuple[PPOTrainResult, Path]) -> None:
    res, root = trained
    assert res.num_timesteps >= 2_000
    assert res.steps_per_second > 0
    assert Path(res.best_model_path) == root / "ppo_ent0.01_seed7" / "best_model.zip"
    for name in ("best_model.zip", "final_model.zip", "train_info.json"):
        assert (root / "ppo_ent0.01_seed7" / name).exists()
    assert [step for step, _ in res.curve] == [1_000, 2_000]
    assert res.best_val_net_cost_eur_day == pytest.approx(min(c for _, c in res.curve))
    assert res.hyperparameters["device"] == "cpu" and res.hyperparameters["n_epochs"] == 10  # SB3 default
    assert res.hyperparameters["ent_coef"] == 0.01  # passed through to SB3
    assert list((root / "runs").glob("ppo_ent0.01_seed7_*/events.out.tfevents.*"))  # TensorBoard log


def test_saved_model_loads_and_acts_in_action_space(
    trained: tuple[PPOTrainResult, Path], sample: pd.DataFrame, cfg: HouseholdConfig
) -> None:
    res, _ = trained
    model = PPO.load(res.best_model_path, device="cpu")
    assert model.observation_space.shape == (OBS_SIZE,)
    env = FlexHomeEnv(data=sample, split="train", config=cfg)
    obs, _ = env.reset(seed=0)
    action, _ = model.predict(obs, deterministic=True)
    assert spaces.Discrete(N_MODES).contains(int(action))
    assert env.action_space.contains(int(action))
    _, reward, *_ = env.step(int(action))
    assert np.isfinite(reward)


def test_best_model_cost_matches_eval_callback(
    trained: tuple[PPOTrainResult, Path], sample: pd.DataFrame, cfg: HouseholdConfig
) -> None:
    """evaluate() on the same fixed days reproduces the EvalCallback value (same SoC, seed, days)."""
    res, _ = trained
    env = FlexHomeEnv(data=sample, split="train", config=cfg)
    days = evaluate(Path(res.best_model_path), env=env, dates=fixed_val_days(env, N_VAL), start_soc=0.5)
    assert len(days) == N_VAL
    assert days["net_cost_eur"].mean() == pytest.approx(res.best_val_net_cost_eur_day, abs=1e-6)
    # A loaded model object works as well.
    again = evaluate(PPO.load(res.best_model_path, device="cpu"), env=env, dates=fixed_val_days(env, N_VAL))
    pd.testing.assert_frame_equal(days, again)


def test_viewer_discovers_trained_ppo_and_plays_a_day(
    trained: tuple[PPOTrainResult, Path], sample: pd.DataFrame, cfg: HouseholdConfig
) -> None:
    _, root = trained
    specs = discover_policies(root)
    assert "PPO (ent0.01_seed7)" in specs
    policy = specs["PPO (ent0.01_seed7)"].factory(cfg)
    assert isinstance(policy, SB3Policy)
    env = make_env(sample, "train", cfg)
    hist = run_day(env, policy, env.days[0], 0.5, seed=0)
    assert len(hist) == 24
    assert hist["action"].between(0, N_MODES - 1).all()
    assert hist["cum_cost_eur"].iloc[-1] == pytest.approx(hist["cost_eur"].sum())


def test_fixed_days_env_cycles_and_rewinds(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    dates = [dt.date(2024, 1, 3), dt.date(2024, 1, 5)]
    env = FixedDaysEnv(gym.make("FlexHomeEnv-v0", data=sample, split="train", config=cfg), dates)
    seen = [env.reset(seed=123)[1] for _ in range(3)]
    assert [s["date"] for s in seen] == ["2024-01-03", "2024-01-05", "2024-01-03"]
    assert all(s["soc"] == 0.5 for s in seen)
    env.rewind()
    obs_a, info = env.reset()
    assert info["date"] == "2024-01-03"
    env.rewind()
    obs_b, _ = env.reset(seed=999)  # the outer seed is ignored: same forecast noise every time
    np.testing.assert_array_equal(obs_a, obs_b)


def test_fixed_val_days_are_spread_and_stable(sample: pd.DataFrame, cfg: HouseholdConfig) -> None:
    env = FlexHomeEnv(data=sample, split="train", config=cfg)
    days = fixed_val_days(env, 5)
    assert days == fixed_val_days(env, 5)
    assert len(days) == 5 and days == sorted(days) and set(days) <= set(env.days)


def test_default_n_envs_is_capped_at_8() -> None:
    assert 1 <= default_n_envs() <= 8


def test_run_name_and_model_dir(tmp_path: Path) -> None:
    assert run_name(42) == "ppo_ent0.0_seed42"
    assert run_name(43, 0.01) == "ppo_ent0.01_seed43"
    assert model_dir(44, tmp_path, ent_coef=0.01) == tmp_path / "ppo_ent0.01_seed44"
