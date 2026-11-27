"""LP behaviour cloning (BC) + PPO fine-tuning experiment for Layer A.

Usage (stages are run in order; each stage reads what the earlier ones saved):
    uv run python scripts/train_bc_ppo.py --stage expert     # Part A: mode expert on val (GATE)
    uv run python scripts/train_bc_ppo.py --stage bc         # Part B: dataset, BC pretraining, BC-only on val
    uv run python scripts/train_bc_ppo.py --stage finetune   # Part C: PPO fine-tuning (3 seeds) + val
    uv run python scripts/train_bc_ppo.py --config configs/bc_ppo_layer_b.yaml --stage expert|bc|finetune|plain_ppo
        # Layer B (battery + EV): same pipeline on MultiDiscrete([5, 3]); plain_ppo = reference PPO without BC
    (use --config configs/bc_ppo_e150.yaml for the 150-epoch variant; the combined table is scripts/bc_ppo_table.py)

All numbers live in the config (configs/bc_ppo.yaml). Every evaluation (91 val days and the 61 val_unseen days,
start SoC 0.5, reset seed 0, deterministic policy) goes through ``evaluate_strategy`` and is recorded in the
project brain (brain/runs.jsonl).
The "bc" stage refuses to run if the mode expert is not at least GATE_EUR_DAY better than SelfConsumption.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import mlflow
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
from flexpilot.agents.shield import shielded
from flexpilot.agents.train_ppo import ENV_ID, train_ppo
from flexpilot.baselines.ev_rules import EV_RULES
from flexpilot.baselines.rules import SelfConsumptionPolicy
from flexpilot.config import HouseholdConfig, _read_yaml, load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import SC_NAME, evaluate_strategy

CONFIG_PATH = PROJECT_ROOT / "configs" / "bc_ppo.yaml"
GATE_EUR_DAY = 0.03  # Layer A: mode expert must beat SelfConsumption by this much (€/day), else stop
GATE_EUR_DAY_B = 0.10  # Layer B: mode expert must beat the best rule by this much on val_unseen61, else stop
MODE_NAMES = ("HOLD", "AUTO", "SAVE_PV", "GRID_HALF", "GRID_FULL")
EXPERT = "Mode expert (LP -> modes)"
SCRIPT = "scripts/train_bc_ppo.py"


def load_yaml(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Config mapping; a ``base: other.yaml`` key is loaded first and deep-merged under this file."""
    return _read_yaml(Path(path))


def describe(name: str, res: dict[str, dict[str, Any]]) -> str:
    out = [name]
    for split, rec in res.items():
        m = rec["metrics"]
        out.append(f"  {split:<10} net {m['cost_eur_day_mean']:.3f} ± {m['cost_eur_day_std']:.3f} €/day ({m['std_over']}), "
                   f"gap {m['opt_gap']:.2f}, b/w/e vs SC {m['better']:.1f}/{m['worse']:.1f}/{m['equal']:.1f}, "
                   f"grid-charge {m['grid_charge_kwh_day']:.2f} kWh/day")  # fmt: skip
    return "\n".join(out)


def gate_passes_b(cfg: HouseholdConfig, env: FlexHomeEnv, soc: float, config_path: Path, record: bool = True) -> bool:
    """Layer B gate: the SHIELDED mode expert is >= GATE_EUR_DAY_B better than the best rule on val_unseen61.

    Deployable vs deployable: every Layer B agent runs behind the EVSafetyShield and the best rule misses no departure. The
    unshielded expert is evaluated and recorded too (so the effect of the shield is visible) but does not decide the gate.
    The threshold is unchanged since the original design (decision of 2026-11-27 after the tariff v2 re-run).
    """
    kw: dict[str, Any] = {"script": SCRIPT, "record": False}
    rules = {n: evaluate_strategy(n, [c(cfg)], env, soc, **kw)["val_unseen"]["metrics"]["cost_eur_day_mean"]
             for n, c in EV_RULES.items()}  # fmt: skip
    best = min(rules, key=lambda n: rules[n])
    plain = evaluate_strategy(EXPERT, [ModeExpertPolicy(cfg)], env, soc, script=SCRIPT, config_path=config_path,
                              note="Layer B mode expert, unshielded (information only)", record=record)  # fmt: skip
    expert = evaluate_strategy(f"{EXPERT}+Shield", [shielded(ModeExpertPolicy(cfg), cfg)], env, soc, script=SCRIPT,
                               config_path=config_path, note="Layer B mode expert behind the EV shield (gate)", record=record)  # fmt: skip
    for label, res in (("unshielded", plain), ("shielded", expert)):
        m = res["val_unseen"]["metrics"]
        print(f"  mode expert {label}: val91 {res['val']['metrics']['cost_eur_day_mean']:.3f} / val_unseen61 "
              f"{m['cost_eur_day_mean']:.3f} €/day, departures below target {m.get('ev_departures_below_target', 0):.0f} "
              f"of {m.get('ev_departures', 0):.0f}")  # fmt: skip
    cost = expert["val_unseen"]["metrics"]["cost_eur_day_mean"]
    gain = rules[best] - cost
    print(f"GATE (Layer B, shielded expert): {expert['val']['metrics']['cost_eur_day_mean']:.3f} (val91) / {cost:.3f} "
          f"(val_unseen61) vs best rule {best} {rules[best]:.3f}: {gain:+.3f} better on val_unseen61 "
          f"(need >= {GATE_EUR_DAY_B}) -> {'PASS' if gain >= GATE_EUR_DAY_B else 'FAIL'}")  # fmt: skip
    return gain >= GATE_EUR_DAY_B


def gate_passes(cfg: HouseholdConfig, env: FlexHomeEnv, soc: float, record: bool = True) -> bool:
    """Part A gate: the mode expert is >= GATE_EUR_DAY better than SelfConsumption on val (the expert is recorded)."""
    kw = {"script": SCRIPT, "record": False}
    expert = evaluate_strategy(EXPERT, [ModeExpertPolicy(cfg)], env, soc, script=SCRIPT, record=record,
                               note="Layer A mode expert (gate)")["val"]["metrics"]  # fmt: skip
    sc = evaluate_strategy(SC_NAME, [SelfConsumptionPolicy(cfg)], env, soc, **kw)["val"]["metrics"]
    gain = sc["cost_eur_day_mean"] - expert["cost_eur_day_mean"]
    print(f"GATE: mode expert {expert['cost_eur_day_mean']:.3f} vs SC {sc['cost_eur_day_mean']:.3f} €/day: "
          f"{gain:+.3f} better (need >= {GATE_EUR_DAY}) -> {'PASS' if gain >= GATE_EUR_DAY else 'FAIL'}")  # fmt: skip
    return gain >= GATE_EUR_DAY


def make_bc_model(cfg: HouseholdConfig, seed: int) -> PPO:
    """PPO with exactly the train_ppo policy (MlpPolicy, SB3 defaults, CPU); the env only gives the spaces."""
    env = DummyVecEnv([lambda: gym.make(ENV_ID, data=load_hourly(), split="train", config=cfg)])
    return PPO("MlpPolicy", env, seed=seed, device="cpu")


def run_gate(cfg: HouseholdConfig, y: dict[str, Any], env: FlexHomeEnv, args: argparse.Namespace, record: bool = True) -> bool:
    if cfg.ev.enabled:
        return gate_passes_b(cfg, env, y["val_start_soc"], args.config, record)
    return gate_passes(cfg, env, y["val_start_soc"], record)


def stage_expert(cfg: HouseholdConfig, y: dict[str, Any], env: FlexHomeEnv, args: argparse.Namespace) -> None:
    run_gate(cfg, y, env, args)


def stage_plain_ppo(cfg: HouseholdConfig, y: dict[str, Any], env: FlexHomeEnv, args: argparse.Namespace) -> None:
    """Reference: plain PPO (SB3 defaults, no behaviour cloning), seeds one after the other, evaluated together."""
    f = y["plain_ppo"]
    df = load_hourly()
    paths: list[str] = []
    for seed in f["seeds"]:
        name = f"layerb_ppo_seed{seed}"
        print(f"\n=== {name}: {f['total_timesteps']:,} steps ===", flush=True)
        res = train_ppo(seed, f["total_timesteps"], f["n_envs"], ent_coef=0.0, data=df, config=cfg,
                        out_dir=PROJECT_ROOT / f["out_root"] / name, eval_every_steps=y["finetune"]["eval_every_steps"],
                        n_val_days=y["finetune"]["n_val_days"], name=name, mlflow_experiment=y["mlflow_experiment"])  # fmt: skip
        paths.append(res.best_model_path)
        print(f"  EvalCallback best on the 30 callback days: {res.best_val_net_cost_eur_day:.3f}")
    name = f"PPO {f['total_timesteps'] // 1000}k ({y['label']})"
    res_all = evaluate_strategy(name, paths, env, y["val_start_soc"], seeds=list(f["seeds"]), script=SCRIPT,
                                config_path=args.config, model_paths=paths, note="plain PPO reference")  # fmt: skip
    print(describe(name, res_all))


def stage_bc(cfg: HouseholdConfig, y: dict[str, Any], env: FlexHomeEnv, args: argparse.Namespace) -> None:
    if not run_gate(cfg, y, env, args, record=False):  # the expert was recorded by --stage expert
        sys.exit("Gate not passed; not continuing.")
    seed, d, b = int(y["seed"]), y["dataset"], y["bc"]
    path = PROJECT_ROOT / d["path"]
    model = make_bc_model(cfg, seed)
    if path.exists():
        data = load_dataset(path)
        print(f"Loaded dataset {path} ({len(data['action'])} samples)")
    else:
        train_env = FlexHomeEnv(data=load_hourly(), split="train", config=cfg)
        print(f"Building dataset: {d['n_episodes']} train episodes ...", flush=True)
        data = build_dataset(train_env, d["n_episodes"], model.gamma, seed, shielded_expert=bool(d.get("shielded_expert", False)),
                             on_progress=lambda n: print(f"  {n} episodes", flush=True) if n % 250 == 0 else None)  # fmt: skip
        save_dataset(data, path)
        print(f"Saved {path}")
    if data["action"].ndim == 1:
        print("Expert actions in the dataset:", {MODE_NAMES[i]: int((data["action"] == i).sum()) for i in range(5)})
    else:  # Layer B: [battery mode, EV mode]
        print("Expert battery modes:", {MODE_NAMES[i]: int((data["action"][:, 0] == i).sum()) for i in range(5)},
              "EV modes:", {m: int((data["action"][:, 1] == i).sum()) for i, m in enumerate(("OFF", "PV_ONLY", "FAST"))})  # fmt: skip

    setup_mlflow(y["mlflow_experiment"])
    with mlflow.start_run(run_name=f"bc_pretrain_{y['label'].replace(' ', '')}") as run:
        mlflow.log_params({**{f"bc_{k}": v for k, v in b.items()}, "n_samples": len(data["action"]),
                           "n_episodes": d["n_episodes"], "gamma": model.gamma, "seed": seed})  # fmt: skip

        def on_epoch(e: EpochLog) -> None:
            mlflow.log_metrics({"train_loss": e.train_loss, "train_ce": e.train_ce, "train_mse": e.train_mse,
                                "train_acc": e.train_acc, "holdout_loss": e.hold_loss, "holdout_ce": e.hold_ce,
                                "holdout_mse": e.hold_mse, "holdout_acc": e.hold_acc}, step=e.epoch)  # fmt: skip
            print(f"  epoch {e.epoch:>3}: train loss {e.train_loss:.4f} acc {e.train_acc:.3f} | "
                  f"holdout loss {e.hold_loss:.4f} acc {e.hold_acc:.3f}", flush=True)  # fmt: skip

        log = pretrain(model, data, lr=b["lr"], batch_size=b["batch_size"], max_epochs=b["max_epochs"],
                       holdout_frac=b["holdout_frac"], patience=b["patience"], seed=seed, on_epoch=on_epoch)  # fmt: skip
        best = min(log, key=lambda e: e.hold_ce)
        print(f"BC finished after {len(log)} epochs; best epoch {best.epoch}: holdout acc {best.hold_acc:.3f}, "
              f"train acc {best.train_acc:.3f}")  # fmt: skip
        mlflow.log_metrics({"best_epoch": best.epoch, "best_holdout_acc": best.hold_acc})
        out = PROJECT_ROOT / b["model_dir"]
        out.mkdir(parents=True, exist_ok=True)
        model.save(out / "best_model.zip")
        print(f"Saved {out / 'best_model.zip'}")
        res = evaluate_strategy(f"BC-only ({y['label']})", [out / "best_model.zip"], env, y["val_start_soc"], seeds=[seed],
                                script=SCRIPT, config_path=args.config, model_paths=[str(out / "best_model.zip")],
                                mlflow_run_id=run.info.run_id, note=f"holdout acc {best.hold_acc:.3f}, {len(log)} epochs")  # fmt: skip
        mlflow.log_metric("val_net_cost_eur_day", res["val"]["metrics"]["cost_eur_day_mean"])
    print(describe(f"BC-only ({y['label']})", res))


def stage_finetune(cfg: HouseholdConfig, y: dict[str, Any], env: FlexHomeEnv, args: argparse.Namespace) -> None:
    f = y["finetune"]
    bc_path = PROJECT_ROOT / y["bc"]["model_dir"] / "best_model.zip"
    if not bc_path.exists():
        sys.exit(f"{bc_path} missing (run --stage bc first)")
    bc_state = PPO.load(bc_path, device="cpu").policy.state_dict()
    df = load_hourly()
    paths: list[str] = []
    for seed in f["seeds"]:
        name = f"bc_ppo_seed{seed}"
        out = PROJECT_ROOT / f["out_root"] / name
        print(f"\n=== {name}: {f['total_timesteps']:,} steps ===", flush=True)
        res = train_ppo(seed, f["total_timesteps"], f["n_envs"], ent_coef=f["ppo"]["ent_coef"], data=df, config=cfg,
                        out_dir=out, eval_every_steps=f["eval_every_steps"], n_val_days=f["n_val_days"],
                        ppo_kwargs={k: v for k, v in f["ppo"].items() if k != "ent_coef"},
                        init_policy=bc_state, name=name, mlflow_experiment=y["mlflow_experiment"])  # fmt: skip
        paths.append(res.best_model_path)
        print(f"  EvalCallback best on the 30 callback days: {res.best_val_net_cost_eur_day:.3f}")
    name = f"BC+PPO ({y['label']})"
    res_all = evaluate_strategy(name, paths, env, y["val_start_soc"], seeds=list(f["seeds"]), script=SCRIPT,
                                config_path=args.config, model_paths=paths, note="finetune 3 seeds")  # fmt: skip
    print(describe(name, res_all))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["expert", "bc", "finetune", "plain_ppo"])
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    y = load_yaml(args.config)
    cfg = load_config(PROJECT_ROOT / y["household_config"]) if "household_config" in y else load_config()
    env = FlexHomeEnv(data=load_hourly(), split="val", config=cfg)
    stages = {"expert": stage_expert, "bc": stage_bc, "finetune": stage_finetune, "plain_ppo": stage_plain_ppo}
    stages[args.stage](cfg, y, env, args)


if __name__ == "__main__":
    main()
