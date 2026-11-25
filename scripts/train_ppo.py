"""Train PPO (Stable-Baselines3, CPU) on FlexHomeEnv-v0, train split.

Usage:
    uv run python scripts/train_ppo.py --seed 42 --total-timesteps 50000
    uv run python scripts/train_ppo.py --seed 42 --total-timesteps 1000000 --n-envs 8
    uv run python scripts/train_ppo.py --seed 43 --total-timesteps 500000 --ent-coef 0.01

Default SB3 PPO hyperparameters except --ent-coef (entropy coefficient, default 0.0 = SB3
default), n_envs subprocess envs (default min(8, CPU count)), EvalCallback every 20k total steps
on the 30 fixed val days of the Q-learning (deterministic, start SoC 0.5).
Saves results/models/ppo_ent<ent_coef>_seed<seed>/best_model.zip and final_model.zip, logs to
MLflow (experiment "flexpilot", run "ppo_ent<ent_coef>_seed<seed>") and TensorBoard (results/runs/;
``uv run tensorboard --logdir results/runs``). With --speed-notes the measured speed and time
estimates for longer runs are written to results/notes/speed.md.
"""

from __future__ import annotations

import argparse
import os
import platform
from pathlib import Path

import numpy as np

from flexpilot.agents.train_ppo import PPOTrainResult, default_n_envs, run_name, train_ppo
from flexpilot.config import load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate, fixed_val_days

NOTES_PATH = PROJECT_ROOT / "results" / "notes" / "speed.md"
ESTIMATE_STEPS = (500_000, 1_000_000, 2_000_000)


def fmt_duration(seconds: float) -> str:
    minutes = seconds / 60
    return f"{minutes:.1f} min" if minutes < 90 else f"{minutes / 60:.1f} h"


def speed_notes(res: PPOTrainResult, nproc: int) -> str:
    """Markdown with the measured speed and linear time estimates for longer runs."""
    lines = [
        "# PPO training speed (CPU)",
        "",
        f"Measured with `scripts/train_ppo.py --seed {res.seed} --total-timesteps {res.total_timesteps}` "
        f"(SB3 PPO defaults, MlpPolicy, `SubprocVecEnv` + `VecMonitor`, device cpu).",
        "",
        f"- Machine: {platform.processor() or platform.machine()}, nproc = {nproc}, n_envs = {res.n_envs}",
        f"- Env steps played: {res.num_timesteps:,} (whole rollouts of n_envs × n_steps)",
        f"- Training time (`model.learn`, incl. evaluations): {res.train_seconds:.1f} s",
        f"- Of that, evaluation on {res.n_val_days} val days every {res.eval_every_steps:,} steps: "
        f"{res.eval_seconds:.1f} s",
        f"- **Speed: {res.steps_per_second:,.0f} env steps/s** (whole run)",
        "",
        "## Estimates (linear in the number of steps, same machine and n_envs, evaluation share included)",
        "",
        "| Steps | Estimated time |",
        "|---:|---:|",
    ]
    for steps in ESTIMATE_STEPS:
        lines.append(f"| {steps:,} | {fmt_duration(steps / res.steps_per_second)} |")
    lines += ["", "Short runs include fixed start-up costs (subprocess start, first rollout), so long runs are "
              "usually slightly faster per step than this estimate.", ""]  # fmt: skip
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--n-envs", type=int, default=default_n_envs(), help="default: min(8, CPU count)")
    parser.add_argument("--ent-coef", type=float, default=0.0, help="PPO entropy coefficient (default 0.0 = SB3)")
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow logging")
    parser.add_argument("--speed-notes", action="store_true", help=f"write speed and estimates to {NOTES_PATH}")
    args = parser.parse_args()

    nproc = os.cpu_count() or 1
    print(f"nproc = {nproc}, n_envs = {args.n_envs}, seed = {args.seed}, total_timesteps = {args.total_timesteps:,}, "
          f"ent_coef = {args.ent_coef} -> {run_name(args.seed, args.ent_coef)}")  # fmt: skip
    cfg = load_config()
    df = load_hourly()
    res = train_ppo(args.seed, args.total_timesteps, args.n_envs, ent_coef=args.ent_coef, data=df, config=cfg,
                    use_mlflow=not args.no_mlflow)  # fmt: skip

    # Cross-check: replay the best model on the same 30 fixed val days through evaluate().
    val_env = FlexHomeEnv(data=df, split="val", config=cfg)
    days = evaluate(Path(res.best_model_path), env=val_env, dates=fixed_val_days(val_env), start_soc=0.5)
    val_cost = float(np.mean(days["net_cost_eur"]))

    print()
    print(f"Env steps:           {res.num_timesteps:,} (requested {res.total_timesteps:,})")
    print(f"Training time:       {res.train_seconds:.1f} s (of which evaluation {res.eval_seconds:.1f} s)")
    print(f"Steps per second:    {res.steps_per_second:,.0f} env steps/s (whole run, n_envs = {res.n_envs})")
    print(f"Best model val cost: {val_cost:.3f} €/day net cost on {len(days)} fixed val days "
          f"(EvalCallback: {res.best_val_net_cost_eur_day:.3f})")  # fmt: skip
    print(f"Saved {res.best_model_path} and {res.final_model_path}")
    if args.speed_notes:
        NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
        NOTES_PATH.write_text(speed_notes(res, nproc), encoding="utf-8")
        print(f"Wrote {NOTES_PATH}")
        for steps in ESTIMATE_STEPS:
            print(f"  estimate {steps:>9,} steps: {fmt_duration(steps / res.steps_per_second)}")


if __name__ == "__main__":
    main()
