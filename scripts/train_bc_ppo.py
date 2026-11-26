"""LP behaviour cloning (BC) + PPO fine-tuning experiment for Layer A.

Usage (stages are run in order; each stage reads what the earlier ones saved):
    uv run python scripts/train_bc_ppo.py --stage expert     # Part A: mode expert on val (GATE)
    uv run python scripts/train_bc_ppo.py --stage bc         # Part B: dataset, BC pretraining, BC-only on val
    uv run python scripts/train_bc_ppo.py --stage finetune   # Part C: PPO fine-tuning (3 seeds) + val
    uv run python scripts/train_bc_ppo.py --stage table      # print + save results/bc_ppo_val.md

All numbers live in configs/bc_ppo.yaml. Every stage appends its val rows (91 val days, start SoC 0.5,
reset seed 0, deterministic policy) to results/tables/bc_ppo_val_runs.csv.
The "bc" stage refuses to run if the mode expert is not at least GATE_EUR_DAY better than SelfConsumption.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import mlflow
import numpy as np
import pandas as pd
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from flexpilot.agents.bc import (
    EpochLog,
    ModeExpertPolicy,
    build_dataset,
    load_dataset,
    pretrain,
    save_dataset,
)
from flexpilot.agents.mlflow_utils import setup_mlflow
from flexpilot.agents.train_ppo import ENV_ID, train_ppo
from flexpilot.baselines.lp_optimum import LPOptimumPolicy
from flexpilot.baselines.rules import SelfConsumptionPolicy
from flexpilot.config import HouseholdConfig, load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate_with_hours, run_metrics

CONFIG_PATH = PROJECT_ROOT / "configs" / "bc_ppo.yaml"
GATE_EUR_DAY = 0.03  # mode expert must beat SelfConsumption by this much (€/day), else stop
MODE_NAMES = ("HOLD", "AUTO", "SAVE_PV", "GRID_HALF", "GRID_FULL")
SC, LP = "SelfConsumption", "LP optimum"
PPO_REF, EXPERT, BC_ONLY = "PPO 500k (existing)", "Mode expert (LP -> modes)", "BC-only"
BC_PPO = "BC+PPO"


def load_yaml(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def mode_histogram(hourly: pd.DataFrame) -> str:
    counts = hourly["mode"].value_counts()
    return " ".join(f"{m}:{100 * counts.get(m, 0) / len(hourly):.0f}%" for m in MODE_NAMES)


class Evaluator:
    """Val protocol shared by all strategies (91 days, start SoC 0.5); SC and LP are the references."""

    def __init__(self, cfg: HouseholdConfig, soc: float) -> None:
        self.cfg, self.soc = cfg, soc
        self.env = FlexHomeEnv(data=load_hourly(), split="val", config=cfg)
        self.sc_days, _ = evaluate_with_hours(SelfConsumptionPolicy(cfg), self.env, soc)
        self.lp_days, self.lp_hours = evaluate_with_hours(LPOptimumPolicy(cfg), self.env, soc)
        self.sc = self.sc_days.set_index("date")["net_cost_eur"]
        self.lp_mean = float(self.lp_days["net_cost_eur"].mean())

    def row(self, strategy: str, policy: Any, seed: float = np.nan) -> dict[str, Any]:
        days, hours = evaluate_with_hours(policy, self.env, self.soc)
        return self._row(strategy, seed, days, hours)

    def reference_rows(self) -> list[dict[str, Any]]:
        sc_hours = evaluate_with_hours(SelfConsumptionPolicy(self.cfg), self.env, self.soc)[1]
        return [self._row(SC, np.nan, self.sc_days, sc_hours), self._row(LP, np.nan, self.lp_days, self.lp_hours)]

    def _row(self, strategy: str, seed: float, days: pd.DataFrame, hours: pd.DataFrame) -> dict[str, Any]:
        m = run_metrics(days, hours, self.sc, self.lp_mean, self.cfg)
        std = float(days["net_cost_eur"].std())
        return {"strategy": strategy, "seed": seed, "net_cost_std_days": std, "modes": mode_histogram(hours), **m}


def save_rows(rows: list[dict[str, Any]], path: Path) -> None:
    """Merge rows into the runs csv (a row with the same strategy + seed is replaced)."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        key = lambda d: d["strategy"] + "|" + d["seed"].astype(str)  # noqa: E731
        old = old[~key(old).isin(key(new))]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False, float_format="%.6f")


def describe(row: dict[str, Any], sc_mean: float) -> str:
    return (f"{row['strategy']}: net {row['net_cost_eur_day']:.3f} ± {row['net_cost_std_days']:.3f} €/day "
            f"(SC {sc_mean:.3f}), gap {row['optimality_gap']:.2f}, better/worse/equal vs SC "
            f"{row['days_better']:.0f}/{row['days_worse']:.0f}/{row['days_equal']:.0f}, "
            f"grid-charge {row['grid_charge_kwh_day']:.2f} kWh/day, modes {row['modes']}")  # fmt: skip


# ---------------------------------------------------------------------------------------
def stage_expert(cfg: HouseholdConfig, y: dict[str, Any], ev: Evaluator) -> bool:
    row = ev.row(EXPERT, ModeExpertPolicy(cfg))
    save_rows([*ev.reference_rows(), row], PROJECT_ROOT / y["runs_path"])
    print(describe(row, float(ev.sc.mean())))
    gain = float(ev.sc.mean()) - row["net_cost_eur_day"]
    ok = gain >= GATE_EUR_DAY
    print(f"GATE: expert is {gain:+.3f} €/day better than SelfConsumption (need >= {GATE_EUR_DAY}) -> "
          f"{'PASS' if ok else 'FAIL, stopping'}")  # fmt: skip
    return ok


def make_bc_model(cfg: HouseholdConfig, seed: int) -> PPO:
    """PPO with exactly the train_ppo policy (MlpPolicy, SB3 defaults, CPU); the env only gives the spaces."""
    env = DummyVecEnv([lambda: gym.make(ENV_ID, data=load_hourly(), split="train", config=cfg)])
    return PPO("MlpPolicy", env, seed=seed, device="cpu")


def stage_bc(cfg: HouseholdConfig, y: dict[str, Any], ev: Evaluator) -> None:
    gate = pd.read_csv(PROJECT_ROOT / y["runs_path"])
    exp = gate[gate["strategy"] == EXPERT]["net_cost_eur_day"]
    if exp.empty or float(ev.sc.mean()) - float(exp.iloc[0]) < GATE_EUR_DAY:
        sys.exit("Gate not passed (run --stage expert first); not continuing.")
    seed, d, b = int(y["seed"]), y["dataset"], y["bc"]
    path = PROJECT_ROOT / d["path"]
    model = make_bc_model(cfg, seed)
    if path.exists():
        data = load_dataset(path)
        print(f"Loaded dataset {path} ({len(data['action'])} samples)")
    else:
        env = FlexHomeEnv(data=load_hourly(), split="train", config=cfg)
        print(f"Building dataset: {d['n_episodes']} train episodes ...", flush=True)
        data = build_dataset(env, d["n_episodes"], model.gamma, seed,
                             on_progress=lambda n: print(f"  {n} episodes", flush=True) if n % 250 == 0 else None)  # fmt: skip
        save_dataset(data, path)
        print(f"Saved {path}")
    print("Expert actions in the dataset:", {MODE_NAMES[i]: int((data["action"] == i).sum()) for i in range(5)})

    setup_mlflow(y["mlflow_experiment"])
    with mlflow.start_run(run_name="bc_pretrain"):
        mlflow.log_params({**{f"bc_{k}": v for k, v in b.items()}, "n_samples": len(data["action"]),
                           "n_episodes": d["n_episodes"], "gamma": model.gamma, "seed": seed})  # fmt: skip

        def on_epoch(e: EpochLog) -> None:
            mlflow.log_metrics({"train_loss": e.train_loss, "train_ce": e.train_ce, "train_mse": e.train_mse,
                                "train_acc": e.train_acc, "holdout_loss": e.hold_loss, "holdout_ce": e.hold_ce,
                                "holdout_mse": e.hold_mse, "holdout_acc": e.hold_acc}, step=e.epoch)  # fmt: skip
            print(f"  epoch {e.epoch:>2}: train loss {e.train_loss:.4f} acc {e.train_acc:.3f} | "
                  f"holdout loss {e.hold_loss:.4f} acc {e.hold_acc:.3f}", flush=True)  # fmt: skip

        pretrain(model, data, lr=b["lr"], batch_size=b["batch_size"], max_epochs=b["max_epochs"],
                 holdout_frac=b["holdout_frac"], patience=b["patience"], seed=seed, on_epoch=on_epoch)  # fmt: skip
        out = PROJECT_ROOT / b["model_dir"]
        out.mkdir(parents=True, exist_ok=True)
        model.save(out / "best_model.zip")
        print(f"Saved {out / 'best_model.zip'}")
        row = ev.row(BC_ONLY, model)
        mlflow.log_metric("val_net_cost_eur_day", row["net_cost_eur_day"])
    save_rows([row], PROJECT_ROOT / y["runs_path"])
    print(describe(row, float(ev.sc.mean())))


def stage_finetune(cfg: HouseholdConfig, y: dict[str, Any], ev: Evaluator) -> None:
    f = y["finetune"]
    bc_path = PROJECT_ROOT / y["bc"]["model_dir"] / "best_model.zip"
    if not bc_path.exists():
        sys.exit(f"{bc_path} missing (run --stage bc first)")
    bc_state = PPO.load(bc_path, device="cpu").policy.state_dict()
    df = load_hourly()
    for seed in f["seeds"]:
        name = f"bc_ppo_seed{seed}"
        out = PROJECT_ROOT / f["out_root"] / name
        print(f"\n=== {name}: {f['total_timesteps']:,} steps ===", flush=True)
        res = train_ppo(seed, f["total_timesteps"], f["n_envs"], ent_coef=f["ppo"]["ent_coef"], data=df, config=cfg,
                        out_dir=out, eval_every_steps=f["eval_every_steps"], n_val_days=f["n_val_days"],
                        ppo_kwargs={k: v for k, v in f["ppo"].items() if k != "ent_coef"},
                        init_policy=bc_state, name=name, mlflow_experiment=y["mlflow_experiment"])  # fmt: skip
        row = ev.row(BC_PPO, res.best_model_path, seed=seed)
        save_rows([row], PROJECT_ROOT / y["runs_path"])
        print(f"{describe(row, float(ev.sc.mean()))}\n  (EvalCallback best on 30 days: {res.best_val_net_cost_eur_day:.3f})")


def stage_table(cfg: HouseholdConfig, y: dict[str, Any], ev: Evaluator) -> None:
    runs_path = PROJECT_ROOT / y["runs_path"]
    # Rebuild every row from the saved models, so the table does not depend on earlier stages' csv writes.
    rows = [*ev.reference_rows(), ev.row(EXPERT, ModeExpertPolicy(cfg))]
    ref = PROJECT_ROOT / y["ppo_reference"]
    if ref.exists():
        rows.append(ev.row(PPO_REF, ref))
    bc_path = PROJECT_ROOT / y["bc"]["model_dir"] / "best_model.zip"
    if bc_path.exists():
        rows.append(ev.row(BC_ONLY, bc_path))
    for seed in y["finetune"]["seeds"]:
        path = PROJECT_ROOT / y["finetune"]["out_root"] / f"bc_ppo_seed{seed}" / "best_model.zip"
        if path.exists():
            rows.append(ev.row(BC_PPO, path, seed=seed))
    runs_path.unlink(missing_ok=True)
    save_rows(rows, runs_path)
    runs = pd.read_csv(runs_path)
    order = [SC, PPO_REF, EXPERT, BC_ONLY, BC_PPO, LP]
    lines = ["| Strategy | Net cost €/day | Opt. gap | Better/worse/equal vs SC | Grid-charge kWh/day |",
             "|---|---:|---:|---:|---:|"]  # fmt: skip
    for strat in order:
        g = runs[runs["strategy"] == strat]
        if g.empty:
            continue
        label = f"{strat} ({len(g)} seeds, mean ± std)" if len(g) > 1 else strat

        def pm(col: str, fmt: str, g: pd.DataFrame = g) -> str:
            return f"{g[col].mean():{fmt}} ± {g[col].std(ddof=1):{fmt}}" if len(g) > 1 else f"{g[col].mean():{fmt}}"

        if len(g) > 1:
            cost = pm("net_cost_eur_day", ".3f")
        else:  # single policy: ± std over the val days
            cost = f"{g['net_cost_eur_day'].iloc[0]:.3f} ± {g['net_cost_std_days'].iloc[0]:.3f}"
        bwe = "/".join(f"{g[c].mean():.0f}" if len(g) == 1 else f"{g[c].mean():.1f}" for c in ("days_better", "days_worse", "days_equal"))  # fmt: skip
        lines.append(f"| {label} | {cost} | {pm('optimality_gap', '.2f')} | {bwe} | {pm('grid_charge_kwh_day', '.2f')} |")
    note = ("Val split, 91 days, start SoC 0.5, deterministic policies. Net cost = bill + wear - terminal value. "
            "Single-policy rows: ± = std over the 91 days; multi-seed rows: ± = std over seeds. "
            "Opt. gap = (strategy - LP) / (SelfConsumption - LP).")  # fmt: skip
    text = "\n".join(lines) + "\n\n" + note + "\n"
    (PROJECT_ROOT / y["table_path"]).write_text(text)
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["expert", "bc", "finetune", "table"])
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    y = load_yaml(args.config)
    cfg = load_config()
    ev = Evaluator(cfg, y["val_start_soc"])
    if args.stage == "expert":
        stage_expert(cfg, y, ev)
    elif args.stage == "bc":
        stage_bc(cfg, y, ev)
    elif args.stage == "finetune":
        stage_finetune(cfg, y, ev)
    else:
        stage_table(cfg, y, ev)


if __name__ == "__main__":
    main()
