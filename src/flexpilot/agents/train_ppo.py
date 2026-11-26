"""PPO training with Stable-Baselines3 (deep RL, Layer A: home battery).

``PPO("MlpPolicy")`` with SB3 default hyperparameters on ``FlexHomeEnv-v0`` (train split), CPU
only, ``n_envs`` parallel envs in subprocesses (``SubprocVecEnv`` + ``VecMonitor``). No
``VecNormalize``: the observation is already scaled to about [-1, 1] (clipped to ±3).

Validation (Validierung) uses an SB3 ``EvalCallback`` on the SAME 30 fixed val days as the
tabular Q-learning (``flexpilot.eval.evaluate.fixed_val_days``): deterministic actions, start
SoC 0.5 and reset seed 0 every day (the seed fixes the forecast noise in the observation), so
``-best_mean_reward`` is the val net cost EUR/day, directly comparable to the Q-learning curve.

Outputs under ``out_dir`` (default results/models/ppo_ent<ent_coef>_seed<seed>/, e.g.
ppo_ent0.01_seed42/): ``best_model.zip`` (best eval), ``final_model.zip``, ``evaluations.npz``
(SB3) and ``train_info.json``. The same name is the MLflow and TensorBoard run name. The only
hyperparameter exposed is the entropy coefficient (``ent_coef``, SB3 default 0.0): it rewards a
less certain policy and so keeps exploration (Exploration) going.
"""

from __future__ import annotations

import datetime as dt
import functools
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import mlflow
import numpy as np
import numpy.typing as npt
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecMonitor

import flexpilot.env  # noqa: F401  (registers FlexHomeEnv-v0)
from flexpilot.agents.mlflow_utils import setup_mlflow
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import Split
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import fixed_val_days

ENV_ID = "FlexHomeEnv-v0"
MODELS_DIR = PROJECT_ROOT / "results" / "models"
RUNS_DIR = PROJECT_ROOT / "results" / "runs"
EVAL_EVERY_STEPS = 20_000  # total env steps (summed over all envs) between evaluations
VAL_START_SOC = 0.5
VAL_RESET_SEED = 0
HYPERPARAMETER_NAMES = (
    "learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range",
    "clip_range_vf", "normalize_advantage", "ent_coef", "vf_coef", "max_grad_norm", "use_sde",
    "target_kl",
)  # fmt: skip


def default_n_envs() -> int:
    """min(8, CPU count)."""
    return min(8, os.cpu_count() or 1)


def run_name(seed: int, ent_coef: float = 0.0) -> str:
    """Run / folder name, e.g. "ppo_ent0.0_seed42" or "ppo_ent0.01_seed43"."""
    return f"ppo_ent{float(ent_coef)}_seed{seed}"


def model_dir(seed: int, root: Path = MODELS_DIR, ent_coef: float = 0.0) -> Path:
    """results/models/ppo_ent<ent_coef>_seed<seed>/ (the viewer discovers ppo_*/best_model.zip)."""
    return root / run_name(seed, ent_coef)


# ---------------------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------------------
class FixedDaysEnv(gym.Wrapper[npt.NDArray[np.float32], np.int64, npt.NDArray[np.float32], np.int64]):
    """Plays a fixed list of days in order: every reset uses the next date, a fixed SoC and seed.

    ``rewind()`` restarts at the first date; the eval callback calls it before every evaluation,
    so each evaluation plays exactly ``dates`` once, in the same order.
    """

    def __init__(
        self, env: gym.Env, dates: list[dt.date], soc: float = VAL_START_SOC, seed: int = VAL_RESET_SEED
    ) -> None:
        super().__init__(env)
        if not dates:
            raise ValueError("FixedDaysEnv needs at least one date")
        self.dates = list(dates)
        self.soc = soc
        self.reset_seed = seed
        self._next = 0

    def rewind(self) -> None:
        self._next = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
        date = self.dates[self._next % len(self.dates)]
        self._next += 1
        opts: dict[str, Any] = {"date": date.isoformat(), "soc": self.soc}
        base: Any = self.env.unwrapped
        if getattr(base, "ev_enabled", False):  # Layer B: the evaluation EV start state is the nominal one (no noise)
            opts["ev_soc"] = base.nominal_ev_soc(date)
        return self.env.reset(seed=self.reset_seed, options=opts)


def _make_env(data: pd.DataFrame | None, split: Split, cfg: HouseholdConfig) -> gym.Env:
    return gym.make(ENV_ID, data=data, split=split, config=cfg)


def _env_factory(data: pd.DataFrame | None, split: Split, cfg: HouseholdConfig) -> Callable[[], gym.Env]:
    # A partial of a module-level function is pickled by reference: unpickling it in a worker
    # process imports this module, and with it flexpilot.env, which registers FlexHomeEnv-v0.
    return functools.partial(_make_env, data, split, cfg)


def make_train_env(
    n_envs: int, seed: int, data: pd.DataFrame | None, cfg: HouseholdConfig, subprocess: bool = True
) -> VecEnv:
    """n_envs FlexHomeEnv-v0 (train split) in subprocesses, wrapped in VecMonitor; seeded seed..seed+n-1."""
    fns = [_env_factory(data, "train", cfg) for _ in range(n_envs)]
    vec: VecEnv = SubprocVecEnv(fns) if subprocess and n_envs > 1 else DummyVecEnv(fns)
    vec.seed(seed)
    return VecMonitor(vec)


def make_val_env(dates: list[dt.date], data: pd.DataFrame | None, cfg: HouseholdConfig, split: Split = "val") -> VecEnv:
    """Single-process eval env that plays ``dates`` in order (start SoC 0.5, reset seed 0)."""
    # VecMonitor like the train env (same wrapper type, episode returns for evaluate_policy).
    return VecMonitor(DummyVecEnv([lambda: FixedDaysEnv(gym.make(ENV_ID, data=data, split=split, config=cfg), dates)]))


# ---------------------------------------------------------------------------------------
# Evaluation callback
# ---------------------------------------------------------------------------------------
class FixedDaysEvalCallback(EvalCallback):
    """``EvalCallback`` that rewinds the fixed val days before each evaluation.

    ``on_eval(step, val_net_cost_eur_day)`` is called after each evaluation (MLflow logging).
    """

    def __init__(self, *args: Any, on_eval: Callable[[int, float], None] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.on_eval = on_eval
        self.history: list[tuple[int, float]] = []
        self.eval_seconds = 0.0

    def _on_step(self) -> bool:
        if not (self.eval_freq > 0 and self.n_calls % self.eval_freq == 0):
            return super()._on_step()
        self.eval_env.env_method("rewind")
        t0 = time.perf_counter()
        keep_going = super()._on_step()
        self.eval_seconds += time.perf_counter() - t0
        cost = -float(self.last_mean_reward)
        self.history.append((self.num_timesteps, cost))
        if self.on_eval is not None:
            self.on_eval(self.num_timesteps, cost)
        return keep_going


# ---------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------
@dataclass
class PPOTrainResult:
    seed: int
    n_envs: int
    total_timesteps: int  # requested
    num_timesteps: int  # actually played (whole rollouts: multiple of n_envs * n_steps)
    train_seconds: float  # wall time of model.learn(), incl. evaluations
    eval_seconds: float
    steps_per_second: float  # num_timesteps / train_seconds
    best_val_net_cost_eur_day: float  # -best mean eval reward (NaN if no evaluation ran)
    best_model_path: str
    final_model_path: str
    n_val_days: int
    eval_every_steps: int
    curve: list[tuple[int, float]] = field(default_factory=list)  # (steps, val net cost EUR/day)
    hyperparameters: dict[str, Any] = field(default_factory=dict)


def ppo_hyperparameters(model: PPO) -> dict[str, Any]:
    """The PPO settings actually used (SB3 defaults unless overridden), for MLflow."""
    hp: dict[str, Any] = {}
    for name in HYPERPARAMETER_NAMES:
        value = getattr(model, name, None)
        if callable(value):  # schedules (lr, clip_range) -> value at progress 1.0 (start)
            value = value(1.0)
        hp[name] = value
    hp["policy"] = "MlpPolicy"
    hp["net_arch"] = str(model.policy.net_arch)
    hp["activation_fn"] = model.policy.activation_fn.__name__
    hp["optimizer"] = model.policy.optimizer_class.__name__
    hp["device"] = str(model.device)
    return hp


def train_ppo(
    seed: int = 42,
    total_timesteps: int = 50_000,
    n_envs: int | None = None,
    *,
    ent_coef: float = 0.0,
    data: pd.DataFrame | None = None,
    config: HouseholdConfig | None = None,
    out_dir: str | Path | None = None,
    tensorboard_dir: str | Path | None = RUNS_DIR,
    eval_every_steps: int = EVAL_EVERY_STEPS,
    val_split: Split = "val",
    n_val_days: int = 30,
    subprocess: bool = True,
    use_mlflow: bool = True,
    ppo_kwargs: dict[str, Any] | None = None,
    verbose: int = 0,
    init_policy: dict[str, Any] | None = None,
    name: str | None = None,
    mlflow_experiment: str | None = None,
) -> PPOTrainResult:
    """Train PPO, keep the best model on the fixed val days, save best and final model.

    ``ent_coef`` is the PPO entropy coefficient (SB3 default 0.0); all other hyperparameters are
    SB3 defaults. ``ppo_kwargs`` overrides SB3 defaults (only used by fast tests).
    MLflow: experiment "flexpilot", run ``run_name(seed, ent_coef)`` (params, eval curve, timing).
    ``init_policy`` (a policy ``state_dict``, e.g. from behaviour cloning) starts from that policy
    instead of a random one; ``name`` / ``mlflow_experiment`` override the run name / MLflow experiment.
    """
    cfg = config or load_config()
    n_envs = n_envs or default_n_envs()
    name = name or run_name(seed, ent_coef)
    out = Path(out_dir) if out_dir is not None else model_dir(seed, ent_coef=ent_coef)
    out.mkdir(parents=True, exist_ok=True)

    val_dates = fixed_val_days(FlexHomeEnv(data=data, split=val_split, config=cfg), n_val_days)

    train_env = make_train_env(n_envs, seed, data, cfg, subprocess=subprocess)
    val_env = make_val_env(val_dates, data, cfg, split=val_split)
    model = PPO(
        "MlpPolicy",
        train_env,
        seed=seed,
        device="cpu",
        verbose=verbose,
        tensorboard_log=str(tensorboard_dir) if tensorboard_dir is not None else None,
        **{"ent_coef": ent_coef, **(ppo_kwargs or {})},
    )
    if init_policy is not None:
        model.policy.load_state_dict(init_policy)
    hp = ppo_hyperparameters(model)  # includes ent_coef

    run_ctx: Any = None
    if use_mlflow:
        setup_mlflow(mlflow_experiment) if mlflow_experiment else setup_mlflow()
        run_ctx = mlflow.start_run(run_name=name)
        mlflow.log_params({**hp, "algo": "PPO", "run_name": name, "seed": seed, "n_envs": n_envs, "total_timesteps": total_timesteps,
                           "vec_env": type(train_env.venv).__name__, "vec_normalize": False, "init_from_bc": init_policy is not None,
                           "eval_every_steps": eval_every_steps, "n_val_days": len(val_dates),
                           "val_start_soc": VAL_START_SOC, "val_reset_seed": VAL_RESET_SEED,
                           "obs_size": int(train_env.observation_space.shape[0])})  # fmt: skip

    def on_eval(step: int, cost: float) -> None:
        if use_mlflow:
            mlflow.log_metric("val_net_cost_eur_day", cost, step=step)
        print(f"  step {step:>9,}: val net cost {cost:.3f} €/day ({len(val_dates)} fixed days)", flush=True)

    callback = FixedDaysEvalCallback(
        val_env,
        n_eval_episodes=len(val_dates),
        eval_freq=max(eval_every_steps // n_envs, 1),
        best_model_save_path=str(out),
        log_path=str(out),
        deterministic=True,
        verbose=0,
        on_eval=on_eval,
    )
    try:
        t0 = time.perf_counter()
        model.learn(total_timesteps=total_timesteps, callback=callback, tb_log_name=name)
        seconds = time.perf_counter() - t0
        final_path = out / "final_model.zip"
        model.save(final_path)
        best_path = out / "best_model.zip"
        if not best_path.exists():  # no evaluation ran (very short run): the final model is the best known
            model.save(best_path)
        best_cost = -float(callback.best_mean_reward) if callback.history else float("nan")
        result = PPOTrainResult(
            seed=seed,
            n_envs=n_envs,
            total_timesteps=total_timesteps,
            num_timesteps=int(model.num_timesteps),
            train_seconds=seconds,
            eval_seconds=callback.eval_seconds,
            steps_per_second=model.num_timesteps / seconds,
            best_val_net_cost_eur_day=best_cost,
            best_model_path=str(best_path),
            final_model_path=str(final_path),
            n_val_days=len(val_dates),
            eval_every_steps=eval_every_steps,
            curve=callback.history,
            hyperparameters=hp,
        )
        (out / "train_info.json").write_text(json.dumps(asdict(result), indent=2, default=str))
        if use_mlflow:
            mlflow.log_metrics({"train_seconds": seconds, "eval_seconds": callback.eval_seconds,
                                "steps_per_second": result.steps_per_second,
                                "num_timesteps": result.num_timesteps})  # fmt: skip
            if callback.history:
                mlflow.log_metric("best_val_net_cost_eur_day", best_cost)
            mlflow.log_param("best_model_path", str(best_path))
        return result
    finally:
        train_env.close()
        val_env.close()
        if run_ctx is not None:
            mlflow.end_run()
