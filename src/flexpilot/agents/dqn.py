"""DQN training with Stable-Baselines3 (course comparison with PPO, Layer A and Layer B).

Same pipeline as ``flexpilot.agents.train_ppo``: ``FlexHomeEnv-v0`` train split, CPU only, ``VecMonitor``, no
``VecNormalize`` (the observation is already scaled), the SAME ``EvalCallback`` on the 30 fixed val days
(deterministic = greedy actions, start SoC 0.5, reset seed 0) and the same output files. Differences:

* Layer A: the env action space ``Discrete(5)`` is used directly.
* Layer B: the env is wrapped with ``FlattenEVAction`` (``MultiDiscrete([5, 3])`` -> ``Discrete(15)``), because DQN needs
  one discrete action. ``DQNPolicy`` maps the action back for evaluation, so the EV safety shield works unchanged.

All hyperparameters live in the ``dqn:`` section of the YAML config (configs/household_default.yaml); nothing is
hard-coded here. SB3 counts ``train_freq`` in vector steps (``n_envs`` transitions each) and ``learning_starts`` /
``target_update_interval`` in total env steps.
"""

from __future__ import annotations

import functools
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import mlflow
import numpy as np
import numpy.typing as npt
import pandas as pd
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecMonitor

import flexpilot.env  # noqa: F401  (registers FlexHomeEnv-v0)
from flexpilot.agents.mlflow_utils import setup_mlflow
from flexpilot.agents.train_ppo import (
    ENV_ID,
    MODELS_DIR,
    RUNS_DIR,
    VAL_RESET_SEED,
    VAL_START_SOC,
    FixedDaysEnv,
    FixedDaysEvalCallback,
)
from flexpilot.config import DEFAULT_CONFIG_PATH, HouseholdConfig, _read_yaml, load_config
from flexpilot.data.splits import Split
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import N_EV_MODES
from flexpilot.env.wrappers import FlattenEVAction
from flexpilot.eval.evaluate import fixed_val_days

# Keys of the ``dqn:`` section that go to SB3's ``DQN(...)`` (the rest steers the training loop).
MODEL_KEYS = (
    "learning_rate", "buffer_size", "learning_starts", "batch_size", "gamma", "train_freq", "gradient_steps",
    "target_update_interval", "exploration_fraction", "exploration_initial_eps", "exploration_final_eps",
)  # fmt: skip
VEC_ENVS = ("dummy", "subproc")


def load_dqn_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """The ``dqn:`` section of a YAML config (``base:`` inheritance applies, so Layer B inherits Layer A's)."""
    raw = _read_yaml(Path(path))
    if not isinstance(raw, dict) or not isinstance(raw.get("dqn"), dict):
        raise ValueError(f"{path} has no 'dqn:' section")
    dqn: dict[str, Any] = dict(raw["dqn"])
    if dqn["vec_env"] not in VEC_ENVS:
        raise ValueError(f"dqn.vec_env must be one of {VEC_ENVS}, got {dqn['vec_env']!r}")
    return dqn


def layer_label(cfg: HouseholdConfig) -> str:
    """"A" (battery) or "B" (battery + EV)."""
    return "B" if cfg.ev.enabled else "A"


def run_name(cfg: HouseholdConfig, seed: int) -> str:
    """Run / folder / MLflow / TensorBoard name, e.g. "dqn_layer_a_seed0"."""
    return f"dqn_layer_{layer_label(cfg).lower()}_seed{seed}"


def model_dir(cfg: HouseholdConfig, seed: int, root: Path = MODELS_DIR) -> Path:
    """results/models/dqn_layer_<a|b>/dqn_layer_<a|b>_seed<seed>/ (not ppo_*: the viewer globs that)."""
    return root / f"dqn_layer_{layer_label(cfg).lower()}" / run_name(cfg, seed)


# ---------------------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------------------
def _make_env(data: pd.DataFrame | None, split: Split, cfg: HouseholdConfig) -> gym.Env:
    env: gym.Env = gym.make(ENV_ID, data=data, split=split, config=cfg)
    return FlattenEVAction(env) if cfg.ev.enabled else env  # Layer B: Discrete(15)


def make_train_env(
    n_envs: int, seed: int, data: pd.DataFrame | None, cfg: HouseholdConfig, vec_env: str = "subproc"
) -> VecEnv:
    """n_envs train-split envs (Discrete actions) in a ``VecMonitor``; "subproc" or "dummy"; seeded seed..seed+n-1."""
    fns = [functools.partial(_make_env, data, "train", cfg) for _ in range(n_envs)]
    vec: VecEnv = SubprocVecEnv(fns) if vec_env == "subproc" and n_envs > 1 else DummyVecEnv(fns)
    vec.seed(seed)
    return VecMonitor(vec)


def make_val_env(dates: list[Any], data: pd.DataFrame | None, cfg: HouseholdConfig, split: Split = "val") -> VecEnv:
    """Eval env that plays ``dates`` in order (start SoC 0.5, reset seed 0).

    The flatten wrapper sits INSIDE ``FixedDaysEnv`` so that ``rewind`` stays reachable through ``env_method``.
    """
    return VecMonitor(DummyVecEnv([lambda: FixedDaysEnv(_make_env(data, split, cfg), dates)]))


# ---------------------------------------------------------------------------------------
# Evaluation policy
# ---------------------------------------------------------------------------------------
class DQNPolicy:
    """A trained DQN model as a ``reset``/``act`` policy (greedy). Layer B: ``Discrete(15)`` -> ``[battery, EV]``."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._model: DQN | None = None

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        if self._model is None:
            self._model = DQN.load(str(self.path), device="cpu")

    def act(self, obs: npt.NDArray[np.float32], env: FlexHomeEnv) -> int | npt.NDArray[np.int64]:
        if self._model is None:
            raise RuntimeError("DQNPolicy.reset() must be called before act()")
        action, _ = self._model.predict(obs, deterministic=True)
        index = int(action)
        return np.array(divmod(index, N_EV_MODES), dtype=np.int64) if env.ev_enabled else index


# ---------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------
class LearningStartsTimer(BaseCallback):
    """Remembers wall time and step when ``learning_starts`` is reached, to time the learning phase separately."""

    def __init__(self, learning_starts: int) -> None:
        super().__init__()
        self.learning_starts = learning_starts
        self.t_learning: float | None = None
        self.steps_at_learning = 0

    def _on_step(self) -> bool:
        if self.t_learning is None and self.num_timesteps >= self.learning_starts:
            self.t_learning, self.steps_at_learning = time.perf_counter(), self.num_timesteps
        return True


@dataclass
class DQNTrainResult:
    seed: int
    layer: str
    n_envs: int
    vec_env: str
    total_timesteps: int
    num_timesteps: int
    train_seconds: float  # wall time of model.learn(), incl. evaluations
    eval_seconds: float
    steps_per_second: float  # whole run
    learning_steps_per_second: float  # after learning_starts only (NaN if learning never started)
    best_val_net_cost_eur_day: float  # -best mean eval reward (NaN if no evaluation ran)
    best_model_path: str
    final_model_path: str
    n_val_days: int
    eval_every_steps: int
    curve: list[tuple[int, float]] = field(default_factory=list)  # (steps, val net cost EUR/day)
    hyperparameters: dict[str, Any] = field(default_factory=dict)


def train_dqn(
    seed: int,
    dqn_cfg: dict[str, Any],
    *,
    data: pd.DataFrame | None = None,
    config: HouseholdConfig | None = None,
    out_dir: str | Path | None = None,
    tensorboard_dir: str | Path | None = RUNS_DIR,
    val_split: Split = "val",
    use_mlflow: bool = True,
    overrides: dict[str, Any] | None = None,
    verbose: int = 0,
    name: str | None = None,
    mlflow_experiment: str | None = None,
) -> DQNTrainResult:
    """Train DQN with the ``dqn:`` config, keep the best model on the fixed val days, save best and final model.

    ``overrides`` replaces entries of ``dqn_cfg`` (speed test, fast tests). MLflow: params, eval curve, timing.
    """
    cfg = config or load_config()
    d: dict[str, Any] = {**dqn_cfg, **(overrides or {})}
    n_envs, total = int(d["n_envs"]), int(d["total_timesteps"])
    name = name or run_name(cfg, seed)
    out = Path(out_dir) if out_dir is not None else model_dir(cfg, seed)
    out.mkdir(parents=True, exist_ok=True)

    val_dates = fixed_val_days(FlexHomeEnv(data=data, split=val_split, config=cfg), int(d["n_val_days"]))
    train_env = make_train_env(n_envs, seed, data, cfg, d["vec_env"])
    val_env = make_val_env(val_dates, data, cfg, val_split)
    model = DQN(
        d["policy"],
        train_env,
        seed=seed,
        device=d["device"],
        verbose=verbose,
        policy_kwargs={"net_arch": list(d["net_arch"])},
        tensorboard_log=str(tensorboard_dir) if tensorboard_dir is not None else None,
        **{k: d[k] for k in MODEL_KEYS},
    )
    hp = {**{k: d[k] for k in MODEL_KEYS}, "policy": d["policy"], "net_arch": str(d["net_arch"]),
          "device": str(model.device), "n_actions": int(model.action_space.n)}  # type: ignore[attr-defined]  # fmt: skip

    run_ctx: Any = None
    if use_mlflow:
        setup_mlflow(mlflow_experiment) if mlflow_experiment else setup_mlflow()
        run_ctx = mlflow.start_run(run_name=name)
        mlflow.log_params({**hp, "algo": "DQN", "run_name": name, "layer": layer_label(cfg), "seed": seed, "n_envs": n_envs,
                           "total_timesteps": total, "vec_env": d["vec_env"], "vec_normalize": False,
                           "eval_every_steps": d["eval_every_steps"], "n_val_days": len(val_dates),
                           "val_start_soc": VAL_START_SOC, "val_reset_seed": VAL_RESET_SEED,
                           "obs_size": int(train_env.observation_space.shape[0])})  # type: ignore[index]  # fmt: skip

    def on_eval(step: int, cost: float) -> None:
        if use_mlflow:
            mlflow.log_metric("val_net_cost_eur_day", cost, step=step)
        print(f"  step {step:>9,}: val net cost {cost:.3f} €/day ({len(val_dates)} fixed days)", flush=True)

    callback = FixedDaysEvalCallback(
        val_env,
        n_eval_episodes=len(val_dates),
        eval_freq=max(int(d["eval_every_steps"]) // n_envs, 1),
        best_model_save_path=str(out),
        log_path=str(out),
        deterministic=True,
        verbose=0,
        on_eval=on_eval,
    )
    timer = LearningStartsTimer(int(d["learning_starts"]))
    try:
        t0 = time.perf_counter()
        model.learn(total_timesteps=total, callback=[timer, callback], tb_log_name=name)
        t1 = time.perf_counter()
        seconds = t1 - t0
        final_path = out / "final_model.zip"
        model.save(final_path)
        best_path = out / "best_model.zip"
        if not best_path.exists():  # no evaluation ran (very short run): the final model is the best known
            model.save(best_path)
        best_cost = -float(callback.best_mean_reward) if callback.history else float("nan")
        learn_sps = float("nan")
        if timer.t_learning is not None and model.num_timesteps > timer.steps_at_learning:
            learn_sps = (model.num_timesteps - timer.steps_at_learning) / (t1 - timer.t_learning)
        result = DQNTrainResult(
            seed=seed, layer=layer_label(cfg), n_envs=n_envs, vec_env=d["vec_env"], total_timesteps=total,
            num_timesteps=int(model.num_timesteps), train_seconds=seconds, eval_seconds=callback.eval_seconds,
            steps_per_second=model.num_timesteps / seconds, learning_steps_per_second=learn_sps,
            best_val_net_cost_eur_day=best_cost, best_model_path=str(best_path), final_model_path=str(final_path),
            n_val_days=len(val_dates), eval_every_steps=int(d["eval_every_steps"]), curve=callback.history,
            hyperparameters=hp,
        )  # fmt: skip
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
