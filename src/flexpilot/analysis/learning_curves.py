"""Learning curves (Lernkurven) of PPO, DQN and BC+PPO from the SB3 EvalCallback logs.

Evaluation only: nothing is trained and nothing is written to the brain. The curves come from the
``evaluations.npz`` files of the current tariff-v2 runs (30 fixed "callback days" of the val split).
Layer B callback curves were evaluated WITHOUT the EV safety shield; the shielded numbers are added as
one extra marker per algorithm (final model, evaluated with ``EVSafetyShield`` on the same 30 days).
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
import pandas as pd  # noqa: E402

from flexpilot import brain  # noqa: E402
from flexpilot.agents.dqn import DQNPolicy  # noqa: E402
from flexpilot.agents.shield import shielded  # noqa: E402
from flexpilot.baselines.ev_rules import EVSmartPVDayPlanPolicy  # noqa: E402
from flexpilot.baselines.lp_optimum import LPOptimumPolicy  # noqa: E402
from flexpilot.baselines.rules import SelfConsumptionPolicy  # noqa: E402
from flexpilot.config import load_config  # noqa: E402
from flexpilot.data.loaders import PROJECT_ROOT  # noqa: E402
from flexpilot.data.splits import load_hourly  # noqa: E402
from flexpilot.env import FlexHomeEnv  # noqa: E402
from flexpilot.eval.evaluate import evaluate, fixed_val_days  # noqa: E402

MODELS = PROJECT_ROOT / "results" / "models"
CONFIGS = PROJECT_ROOT / "configs"
CURVE_COLUMNS = ["layer", "algo", "seed", "env_steps", "cost_eur_per_day"]
BC_ALGO = "BC+PPO"
TARIFF = "netzebw_2026_v2"
COLORS = {"PPO": "#0072B2", "DQN": "#D55E00", BC_ALGO: "#009E73"}  # Okabe-Ito (colour-blind safe)


@dataclass(frozen=True)
class AlgoSpec:
    """Where the logs and final models of one algorithm live."""

    label: str
    folder: str  # below results/models
    run: str  # run directory name with {seed}
    seeds: tuple[int, ...]
    kind: str  # "ppo" or "dqn" (how the .zip is loaded)


@dataclass(frozen=True)
class LayerSpec:
    name: str
    config: str
    algos: tuple[AlgoSpec, ...]
    bc_only: str  # BC-only model below results/models
    rule: str  # strongest rule on this layer
    brain_names: dict[str, str]  # algo -> brain strategy name (shield variant for Layer B)
    brain_names_plain: dict[str, str]  # algo -> brain strategy name without shield


LAYERS: dict[str, LayerSpec] = {
    "A": LayerSpec(
        "A", "household_default.yaml",
        (AlgoSpec("PPO", "", "ppo_ent0.0_seed{seed}", (42, 43, 44), "ppo"),
         AlgoSpec("DQN", "dqn_layer_a", "dqn_layer_a_seed{seed}", (0, 1, 2), "dqn"),
         AlgoSpec(BC_ALGO, "bc_ppo_e150", "bc_ppo_seed{seed}", (0, 1, 2), "ppo")),
        "bc_ppo_e150/bc_only/best_model.zip", "SelfConsumption",
        {"PPO": "PPO 500k ent_coef=0", "DQN": "DQN 500k", BC_ALGO: "BC+PPO (150 ep)"},
        {"PPO": "PPO 500k ent_coef=0", "DQN": "DQN 500k", BC_ALGO: "BC+PPO (150 ep)"},
    ),
    "B": LayerSpec(
        "B", "household_layer_b.yaml",
        (AlgoSpec("PPO", "layerb_ppo", "layerb_ppo_seed{seed}", (0, 1, 2), "ppo"),
         AlgoSpec("DQN", "dqn_layer_b", "dqn_layer_b_seed{seed}", (0, 1, 2), "dqn"),
         AlgoSpec(BC_ALGO, "bc_ppo_layer_b", "bc_ppo_seed{seed}", (0, 1, 2), "ppo")),
        "bc_ppo_layer_b/bc_only/best_model.zip", "EV_SmartPV_dayplan",
        {"PPO": "PPO 500k (Layer B)+Shield", "DQN": "DQN 500k (Layer B)+Shield", BC_ALGO: "BC+PPO (Layer B)+Shield"},
        {"PPO": "PPO 500k (Layer B)", "DQN": "DQN 500k (Layer B)", BC_ALGO: "BC+PPO (Layer B)"},
    ),
}


def run_dir(spec: AlgoSpec, seed: int, root: Path = MODELS) -> Path:
    """Model directory of one training run."""
    return root / spec.folder / spec.run.format(seed=seed)


def reward_to_cost(rewards: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Mean eval reward per evaluation -> net cost in EUR/day.

    ``evaluations.npz['results']`` has shape (n_evals, n_days): the undiscounted return of one episode
    (= one day) is the sum of the step rewards. ``evaluate_strategy`` defines the daily net cost as
    ``net_cost_eur = -hist['reward'].sum()`` (day_metrics), so cost = -return; the curve is the mean
    over the days of each evaluation.
    """
    arr = np.asarray(rewards, dtype=float)
    return -arr.mean(axis=-1)


def load_curves(layers: tuple[str, ...] = ("A", "B"), root: Path = MODELS) -> pd.DataFrame:
    """Tidy table [layer, algo, seed, env_steps, cost_eur_per_day] from the evaluations.npz files."""
    rows: list[dict[str, Any]] = []
    for layer in layers:
        for spec in LAYERS[layer].algos:
            for seed in spec.seeds:
                with np.load(run_dir(spec, seed, root) / "evaluations.npz") as npz:
                    steps, cost = npz["timesteps"], reward_to_cost(npz["results"])
                rows += [{"layer": layer, "algo": spec.label, "seed": seed, "env_steps": int(s),
                          "cost_eur_per_day": float(c)} for s, c in zip(steps, cost, strict=True)]
    return pd.DataFrame(rows, columns=CURVE_COLUMNS)


def add_bc_start(df: pd.DataFrame, layer: str, bc_cost: float) -> pd.DataFrame:
    """Add the BC-only policy as step 0 of every BC+PPO seed (fine-tuning steps start after BC)."""
    seeds = sorted(df[(df["layer"] == layer) & (df["algo"] == BC_ALGO)]["seed"].unique())
    start = pd.DataFrame([{"layer": layer, "algo": BC_ALGO, "seed": s, "env_steps": 0,
                           "cost_eur_per_day": bc_cost} for s in seeds], columns=CURVE_COLUMNS)
    return pd.concat([df, start], ignore_index=True)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and std (ddof=1) over seeds per (layer, algo, env_steps).

    Seeds with different evaluation steps are linearly interpolated onto the union of all steps inside
    the range every seed covers. Columns: layer, algo, env_steps, mean, std, n_seeds.
    """
    out: list[pd.DataFrame] = []
    for (layer, algo), g in df.groupby(["layer", "algo"], sort=False):
        per_seed = {s: x.sort_values("env_steps") for s, x in g.groupby("seed")}
        lo = max(x["env_steps"].min() for x in per_seed.values())
        hi = min(x["env_steps"].max() for x in per_seed.values())
        grid = np.array(sorted({s for x in per_seed.values() for s in x["env_steps"] if lo <= s <= hi}), dtype=float)
        mat = np.vstack([np.interp(grid, x["env_steps"], x["cost_eur_per_day"]) for x in per_seed.values()])
        std = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros(len(grid))
        out.append(pd.DataFrame({"layer": layer, "algo": algo, "env_steps": grid.astype(int),
                                 "mean": mat.mean(axis=0), "std": std, "n_seeds": mat.shape[0]}))
    return pd.concat(out, ignore_index=True)


def first_step_below(agg: pd.DataFrame, layer: str, algo: str, threshold: float) -> int | None:
    """First env step at which the seed-mean curve is below ``threshold`` (None = never)."""
    g = agg[(agg["layer"] == layer) & (agg["algo"] == algo) & (agg["mean"] < threshold)]
    return int(g["env_steps"].min()) if len(g) else None


# ---------------------------------------------------------------------------------------
# Evaluation only (no training): references, BC-only start point, final models with/without shield
# ---------------------------------------------------------------------------------------
def make_env(layer: str) -> FlexHomeEnv:
    """Val-split env of the layer (the callback used the val split)."""
    return FlexHomeEnv(data=load_hourly(), split="val", config=load_config(CONFIGS / LAYERS[layer].config))


def callback_days(env: FlexHomeEnv) -> list[dt.date]:
    """The 30 fixed days of the EvalCallback (same function the training used)."""
    return fixed_val_days(env)


def _policy(kind: str, path: Path) -> Any:
    return DQNPolicy(path) if kind == "dqn" else path


def _mean_cost(per_day: pd.DataFrame) -> float:
    return float(per_day["net_cost_eur"].mean())


def reference_costs(layer: str, env: FlexHomeEnv, days: list[dt.date]) -> dict[str, float]:
    """Strongest rule and LP optimum on the callback days (EUR/day)."""
    rule = EVSmartPVDayPlanPolicy(env.cfg) if layer == "B" else SelfConsumptionPolicy(env.cfg)
    return {"rule": _mean_cost(evaluate(rule, env=env, dates=days)),
            "lp": _mean_cost(evaluate(LPOptimumPolicy(env.cfg), env=env, dates=days))}


def bc_only_cost(layer: str, env: FlexHomeEnv, days: list[dt.date], models: Path = MODELS) -> float:
    """BC-only policy on the callback days; Layer B with the shield (the BC+PPO curve start)."""
    spec = LAYERS[layer]
    policy: Any = models / spec.bc_only
    if layer == "B":
        policy = shielded(policy, env.cfg)
    return _mean_cost(evaluate(policy, env=env, dates=days))


def final_model_eval(layer: str, env: FlexHomeEnv, days: list[dt.date], shield: bool,
                     models: Path = MODELS) -> pd.DataFrame:
    """final_model.zip of every algorithm/seed on the callback days.

    Columns: layer, algo, seed, shield, final_step, cost_eur_per_day, departures, missed (Layer B only).
    """
    rows: list[dict[str, Any]] = []
    for spec in LAYERS[layer].algos:
        for seed in spec.seeds:
            d = run_dir(spec, seed, models)
            policy = _policy(spec.kind, d / "final_model.zip")
            if shield:
                policy = shielded(policy, env.cfg)
            res = evaluate(policy, env=env, dates=days)
            info = json.loads((d / "train_info.json").read_text())
            rows.append({"layer": layer, "algo": spec.label, "seed": seed, "shield": shield,
                         "final_step": int(info["num_timesteps"]), "cost_eur_per_day": _mean_cost(res),
                         "departures": float(res["ev_departures"].sum()) if "ev_departures" in res else 0.0,
                         "missed": float(res["ev_departures_below_target"].sum()) if "ev_departures" in res else 0.0})
    return pd.DataFrame(rows)


def brain_val_unseen(layer: str, strategy: str, runs_path: Path = brain.RUNS_PATH) -> tuple[float, float] | None:
    """Latest v2 val_unseen result (mean, std over seeds) of a strategy from the brain; None if absent."""
    found: tuple[float, float] | None = None
    for line in runs_path.read_text().splitlines():
        r = json.loads(line)
        if (r.get("tariff_version") == TARIFF and r.get("layer") == layer and r.get("strategy") == strategy
                and r.get("split") == "val_unseen"):
            m = r["metrics"]
            found = (float(m["cost_eur_day_mean"]), float(m["cost_eur_day_std"]))
    return found


# ---------------------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------------------
def plot_learning_curves(agg: pd.DataFrame, layer: str, refs: dict[str, float], bc_start: float,
                         finals: pd.DataFrame | None = None, out_stem: Path | None = None) -> plt.Figure:
    """One figure for one layer: mean ± 1 std band per algorithm, rule and LP reference lines.

    Layer B (``finals`` given): curves are unshielded; per algorithm one marker (mean ± std over seeds) at the
    final step shows the final model WITH shield, joined to the curve end by a dotted line labelled "+ shield".
    """
    spec = LAYERS[layer]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for algo, color in COLORS.items():
        g = agg[(agg["layer"] == layer) & (agg["algo"] == algo)]
        label = f"{algo} (fine-tuning steps)" if algo == BC_ALGO else algo
        ax.plot(g["env_steps"], g["mean"], color=color, lw=1.8, label=label)
        ax.fill_between(g["env_steps"], g["mean"] - g["std"], g["mean"] + g["std"], color=color, alpha=0.18, lw=0)
        if finals is not None:
            f = finals[(finals["algo"] == algo) & finals["shield"]]
            x, y_end = float(f["final_step"].mean()), float(g["mean"].iloc[-1])
            ax.errorbar([x], [f["cost_eur_per_day"].mean()], yerr=[f["cost_eur_per_day"].std(ddof=1)], fmt="D",
                        color=color, mfc="white", ms=7, capsize=3, zorder=5)
            ax.plot([x, x], [y_end, f["cost_eur_per_day"].mean()], ls=":", color=color, lw=1.4)
            ax.annotate("+ shield", (x, (y_end + f["cost_eur_per_day"].mean()) / 2), xytext=(5, 0),
                        textcoords="offset points", fontsize=8, color=color, va="center")
    ax.plot([0], [bc_start], "o", color=COLORS[BC_ALGO], ms=8, zorder=6)
    ax.annotate("after BC" + (" (+ shield)" if layer == "B" else ""), (0, bc_start), xytext=(8, -14),
                textcoords="offset points", fontsize=8, color=COLORS[BC_ALGO])
    ax.axhline(refs["rule"], color="0.25", ls="--", lw=1.2, label=f"strongest rule ({spec.rule})")
    ax.axhline(refs["lp"], color="0.55", ls="--", lw=1.2, label="LP optimum (perfect foresight)")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Cost €/day (lower = better)")
    title = f"Layer {layer}: learning curves"
    if layer == "B":
        title += " - training curves (no shield, callback days)"
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    note = "Curves on callback days; final results on val_unseen61."
    if layer == "B":
        note += "\nLines: no shield. Diamonds: final model with shield."
    if layer == "B":  # the first evaluations (~7-8 EUR/day) would flatten the interesting part: clip the axis
        ax.set_ylim(refs["lp"] - 0.1, 3.6)
        note += " Axis clipped at 3.6 (first PPO/DQN evaluations: 7-8 €/day)."
    else:
        ax.set_ylim(refs["lp"] - 0.04, None)
    fig.text(0.01, 0.01, note, fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if out_stem is not None:
        out_stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_stem.with_suffix(".png"), dpi=150)
        fig.savefig(out_stem.with_suffix(".svg"))
    return fig
