"""Train the tabular Q-learning agent on the train days, several seeds.

Usage:
    uv run python scripts/train_q_learning.py --episodes 20000 --seeds 42 43 44

Every ``--eval-every`` episodes the greedy policy is evaluated on 30 fixed val days (start SoC
0.5); the mean net cost/day goes to MLflow (experiment "flexpilot", run "q_learning_seed<seed>")
and to results/tables/q_learning_curve_seed<seed>.csv. Q-tables are saved to
results/models/q_table_seed<seed>.npy (visit counts next to them). If one seed takes longer than
10 minutes, the remaining seeds are skipped.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flexpilot.agents.q_learning import (  # noqa: E402
    Discretiser,
    QLearningAgent,
    greedy_net_cost,
    train,
)
from flexpilot.baselines.lp_optimum import LPOptimumPolicy  # noqa: E402
from flexpilot.baselines.rules import SelfConsumptionPolicy  # noqa: E402
from flexpilot.config import HouseholdConfig, load_config  # noqa: E402
from flexpilot.data.loaders import PROJECT_ROOT  # noqa: E402
from flexpilot.data.splits import load_hourly  # noqa: E402
from flexpilot.env import FlexHomeEnv  # noqa: E402
from flexpilot.eval.evaluate import run_episode as play_policy  # noqa: E402
from flexpilot.eval.plots import CHARGE, DISCHARGE, INK_2, SOC, _style  # noqa: E402

MODEL_DIR = PROJECT_ROOT / "results" / "models"
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
N_VAL_DAYS = 30
START_SOC = 0.5
TIME_BUDGET_S = 600.0


def fixed_val_days(env: FlexHomeEnv, n: int = N_VAL_DAYS) -> list[dt.date]:
    """n val days spread evenly over the split (every k-th day), always the same list."""
    step = max(len(env.days) // n, 1)
    return env.days[::step][:n]


def reference_cost(env: FlexHomeEnv, policy: object, dates: list[dt.date]) -> float:
    """Mean net cost/day of a baseline policy on the given dates."""
    return float(np.mean([-play_policy(env, policy, d.isoformat(), START_SOC)["reward"].sum() for d in dates]))


def setup_mlflow() -> None:
    """Local tracking store under mlruns/ (git-ignored) unless MLFLOW_TRACKING_URI is set."""
    import os

    if "MLFLOW_TRACKING_URI" not in os.environ:
        store = PROJECT_ROOT / "mlruns"
        store.mkdir(exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
    mlflow.set_experiment("flexpilot")


def train_seed(
    seed: int, n_episodes: int, eval_every: int, df: pd.DataFrame, cfg: HouseholdConfig, val_dates: list[dt.date]
) -> tuple[QLearningAgent, pd.DataFrame, float]:
    train_env = FlexHomeEnv(data=df, split="train", config=cfg)
    val_env = FlexHomeEnv(data=df, split="val", config=cfg)
    disc = Discretiser()
    agent = QLearningAgent(n_episodes=n_episodes, seed=seed)

    with mlflow.start_run(run_name=f"q_learning_seed{seed}"):
        mlflow.log_params({**agent.hyperparameters(), "eval_every": eval_every, "n_val_days": len(val_dates),
                           "val_start_soc": START_SOC, "state": "soc10 x price3 x hour6 x pv2 (+ rel_soc3 in block 5) = 480"})  # fmt: skip

        def on_eval(episode: int, cost: float) -> None:
            mlflow.log_metric("val_net_cost_eur_day", cost, step=episode)
            mlflow.log_metric("epsilon", agent.epsilon, step=episode)
            if episode % (eval_every * 10) == 0:
                print(f"  seed {seed} ep {episode:>6}: val net cost {cost:.3f} €/day, eps {agent.epsilon:.3f}")

        res = train(train_env, agent, n_episodes, eval_every=eval_every, env_seed=seed, on_eval=on_eval,
                    eval_fn=lambda a: greedy_net_cost(val_env, a, disc, val_dates, START_SOC))  # fmt: skip
        mlflow.log_metric("train_seconds", res.seconds)
        mlflow.log_metric("unvisited_state_share", agent.unvisited_state_share())

    curve = pd.DataFrame(res.curve, columns=["episode", "val_net_cost_eur_day"])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    curve.to_csv(TABLE_DIR / f"q_learning_curve_seed{seed}.csv", index=False, float_format="%.5f")
    agent.save(MODEL_DIR / f"q_table_seed{seed}.npy")
    return agent, curve, res.seconds


def plot_curve(curves: dict[int, pd.DataFrame], sc_cost: float, lp_cost: float, path: Path) -> Path:
    """Mean ± std over seeds of the val net cost vs training episodes, with reference lines."""
    episodes = next(iter(curves.values()))["episode"].to_numpy()
    values = np.stack([c["val_net_cost_eur_day"].to_numpy() for c in curves.values()])
    mean, std = values.mean(axis=0), values.std(axis=0)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    _style(ax)
    label = f"Q-learning (mean ± std, {len(curves)} seed{'s' if len(curves) > 1 else ''})"
    ax.fill_between(episodes, mean - std, mean + std, color=SOC, alpha=0.2, lw=0)
    ax.plot(episodes, mean, color=SOC, lw=2, label=label)
    ax.axhline(sc_cost, color=DISCHARGE, lw=2, ls="--", label=f"SelfConsumption ({sc_cost:.2f} €)")
    ax.axhline(lp_cost, color=CHARGE, lw=2, ls="--", label=f"LP optimum, perfect foresight ({lp_cost:.2f} €)")
    for y, text in ((sc_cost, "SelfConsumption"), (lp_cost, "LP optimum")):
        ax.annotate(text, (episodes[0], y), xytext=(0, 3), textcoords="offset points", va="bottom",
                    color=INK_2, fontsize=9)  # fmt: skip
    ax.set_xlabel("Training episodes (days)", color=INK_2)
    ax.set_ylabel("Val net cost €/day (30 fixed days)", color=INK_2)
    ax.set_title("Tabular Q-learning: learning curve (Lernkurve)", loc="left")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=20_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--eval-every", type=int, default=500)
    args = parser.parse_args()

    cfg = load_config()
    df = load_hourly()
    ref_env = FlexHomeEnv(data=df, split="val", config=cfg)
    val_dates = fixed_val_days(ref_env)
    sc_cost = reference_cost(ref_env, SelfConsumptionPolicy(cfg), val_dates)
    lp_cost = reference_cost(ref_env, LPOptimumPolicy(cfg), val_dates)
    print(f"{len(val_dates)} fixed val days {val_dates[0]} .. {val_dates[-1]}: "
          f"SelfConsumption {sc_cost:.3f} €/day, LP {lp_cost:.3f} €/day")  # fmt: skip

    setup_mlflow()
    curves: dict[int, pd.DataFrame] = {}
    summary = []
    for seed in args.seeds:
        agent, curve, seconds = train_seed(seed, args.episodes, args.eval_every, df, cfg, val_dates)
        curves[seed] = curve
        unvisited = agent.unvisited_state_share()
        unvisited_sa = float((agent.visits == 0).mean())
        summary.append((seed, seconds, unvisited, unvisited_sa, curve["val_net_cost_eur_day"].iloc[-1]))
        print(f"Seed {seed}: {seconds:.1f} s, unvisited states {100 * unvisited:.1f} %, "
              f"unvisited (state, action) pairs {100 * unvisited_sa:.1f} %, "
              f"final val net cost {curve['val_net_cost_eur_day'].iloc[-1]:.3f} €/day")  # fmt: skip
        if seconds > TIME_BUDGET_S and seed != args.seeds[-1]:
            print(f"STOP: seed {seed} took {seconds / 60:.1f} min > 10 min; remaining seeds skipped.")
            break

    path = plot_curve(curves, sc_cost, lp_cost, FIG_DIR / "q_learning_curve.png")
    print("\nSeed  time [s]  unvisited states  unvisited (s,a)  final val €/day")
    for seed, sec, un, un_sa, final in summary:
        print(f"{seed:>4}  {sec:>8.1f}  {100 * un:>15.1f} %  {100 * un_sa:>14.1f} %  {final:>15.3f}")
    print(f"Learning curve: {path}")


if __name__ == "__main__":
    main()
