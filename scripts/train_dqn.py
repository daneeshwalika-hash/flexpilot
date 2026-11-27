"""Train and evaluate DQN (Stable-Baselines3, CPU) for the course comparison with PPO.

Usage:
    uv run python scripts/train_dqn.py --layer A --speed-test             # 20k steps, seed 0, prints the time estimate
    uv run python scripts/train_dqn.py --layer A --stage train --seed 0   # one seed (sequential runs: scripts/run_dqn_all.sh)
    uv run python scripts/train_dqn.py --layer B --stage eval             # val91 + val_unseen61 via evaluate_strategy

Layer A uses configs/household_default.yaml, Layer B configs/household_layer_b.yaml (Discrete(15) via FlattenEVAction).
All hyperparameters come from the ``dqn:`` section of the config. Evaluation records the best (EvalCallback) models of all
seeds in the brain (brain/runs.jsonl); Layer B is evaluated without and with the EV safety shield. The test split is never
touched.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from flexpilot.agents.dqn import DQNPolicy, load_dqn_config, model_dir, run_name, train_dqn
from flexpilot.agents.shield import shielded
from flexpilot.config import load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate_strategy

CONFIGS = {"A": PROJECT_ROOT / "configs" / "household_default.yaml", "B": PROJECT_ROOT / "configs" / "household_layer_b.yaml"}
SCRIPT = "scripts/train_dqn.py"
SPEED_STEPS = 20_000
SPEED_RUNS = 6  # 2 layers x 3 seeds
SPEED_LIMIT_HOURS = 2.5


def fmt_hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f} h ({seconds / 60:.0f} min)"


def speed_test(layer: str, vec_env: str | None) -> None:
    cfg_path = CONFIGS[layer]
    cfg, dqn = load_config(cfg_path), load_dqn_config(cfg_path)
    overrides: dict[str, Any] = {"total_timesteps": SPEED_STEPS}
    if vec_env:
        overrides["vec_env"] = vec_env
    print(f"Speed test: Layer {layer}, seed 0, {SPEED_STEPS:,} steps, vec_env {vec_env or dqn['vec_env']}, n_envs {dqn['n_envs']}")
    res = train_dqn(0, dqn, data=load_hourly(), config=cfg, out_dir=Path("/tmp/fp_dqn_speed"), tensorboard_dir=None,
                    use_mlflow=False, overrides=overrides)  # fmt: skip
    total = int(dqn["total_timesteps"])
    whole = total / res.steps_per_second
    learn = total / res.learning_steps_per_second
    print(f"\nSteps/s whole 20k run (incl. {dqn['learning_starts']:,} warm-up steps without training): {res.steps_per_second:,.0f}")
    print(f"Steps/s after learning_starts (training every vec step, incl. evaluations): {res.learning_steps_per_second:,.0f}")
    print(f"Estimate per 500k run: {fmt_hours(learn)} (conservative, learning-phase speed); {fmt_hours(whole)} (whole-run speed)")
    print(f"Estimate for {SPEED_RUNS} runs of {total:,}: {fmt_hours(SPEED_RUNS * learn)} -> limit {SPEED_LIMIT_HOURS} h: "
          f"{'OK' if SPEED_RUNS * learn / 3600 <= SPEED_LIMIT_HOURS else 'TOO SLOW'}")  # fmt: skip


def train(layer: str, seed: int) -> None:
    cfg_path = CONFIGS[layer]
    cfg, dqn = load_config(cfg_path), load_dqn_config(cfg_path)
    print(f"=== {run_name(cfg, seed)}: {dqn['total_timesteps']:,} steps, n_envs {dqn['n_envs']} ({dqn['vec_env']}) ===", flush=True)
    res = train_dqn(seed, dqn, data=load_hourly(), config=cfg)
    print(f"Done in {res.train_seconds / 60:.1f} min ({res.steps_per_second:,.0f} steps/s); EvalCallback best on the "
          f"{res.n_val_days} callback days: {res.best_val_net_cost_eur_day:.3f} €/day; saved {res.best_model_path}")  # fmt: skip


def describe(name: str, res: dict[str, dict[str, Any]]) -> str:
    out = [name]
    for split, rec in res.items():
        m = rec["metrics"]
        line = (f"  {split:<10} net {m['cost_eur_day_mean']:.3f} ± {m['cost_eur_day_std']:.3f} €/day ({m['std_over']}), "
                f"gap {m['opt_gap']:.2f}, b/w/e {m['better']:.1f}/{m['worse']:.1f}/{m['equal']:.1f}, "
                f"grid-charge {m['grid_charge_kwh_day']:.2f} kWh/day")  # fmt: skip
        if "ev_departures" in m:
            per_seed = [int(s["ev_departures_below_target"]) for s in rec["per_seed"]]
            line += (f", missed departures per seed {per_seed} of {m['ev_departures']:.0f}, "
                     f"EV shortfall {m['ev_shortfall_kwh_day']:.2f} kWh/day")  # fmt: skip
        out.append(line)
    return "\n".join(out)


def evaluate(layer: str) -> None:
    cfg_path = CONFIGS[layer]
    cfg, dqn = load_config(cfg_path), load_dqn_config(cfg_path)
    env = FlexHomeEnv(data=load_hourly(), split="val", config=cfg)  # val only: the test split is never touched here
    seeds = [int(s) for s in dqn["seeds"]]
    paths = [str(model_dir(cfg, s) / "best_model.zip") for s in seeds]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing models: {missing}")
    name = f"DQN {int(dqn['total_timesteps']) // 1000}k" + (" (Layer B)" if layer == "B" else "")
    policies = [DQNPolicy(p) for p in paths]
    kw: dict[str, Any] = {"seeds": seeds, "script": SCRIPT, "config_path": cfg_path, "model_paths": paths}
    res = evaluate_strategy(name, policies, env, 0.5, note="plain DQN, best EvalCallback checkpoint", **kw)
    print(describe(name, res))
    if layer == "B":
        sname = f"{name}+Shield"
        res_s = evaluate_strategy(sname, [shielded(DQNPolicy(p), cfg) for p in paths], env, 0.5,
                                  note="plain DQN + EV safety shield, no retraining", **kw)  # fmt: skip
        print(describe(sname, res_s))
        cost = {k: res_s[k]["metrics"]["cost_eur_day_mean"] - res[k]["metrics"]["cost_eur_day_mean"] for k in res}
        print("Cost of safety (shielded - plain) €/day: " + ", ".join(f"{k} {v:+.3f}" for k, v in cost.items()))
    print(f"seeds {seeds}; gap numbers are relative to {res['val_unseen']['metrics']['reference']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layer", choices=["A", "B"], required=True)
    parser.add_argument("--stage", choices=["train", "eval"], default="train")
    parser.add_argument("--seed", type=int, default=0, help="seed for --stage train")
    parser.add_argument("--speed-test", action="store_true", help=f"{SPEED_STEPS:,} steps, seed 0, print the time estimate")
    parser.add_argument("--vec-env", choices=["dummy", "subproc"], help="speed test only: override dqn.vec_env")
    args = parser.parse_args()
    if args.speed_test:
        speed_test(args.layer, args.vec_env)
    elif args.stage == "train":
        train(args.layer, args.seed)
    else:
        evaluate(args.layer)


if __name__ == "__main__":
    main()
