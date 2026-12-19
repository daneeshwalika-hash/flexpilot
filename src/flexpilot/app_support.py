"""Policy discovery and hour-by-hour episode stepping for the live simulator viewer.

No Streamlit imports here, so everything is testable with pytest. The viewer
(``app/live_sim.py``) drives the same ``FlexHomeEnv`` that is used for training.

Policy hooks
------------
Actions are the env's 5 operating modes (``flexpilot.env.flex_home_env.Mode``): 0 HOLD,
1 AUTO (self-consumption), 2 SAVE_PV, 3 GRID_HALF, 4 GRID_FULL. ``info["mode"]`` carries the
mode name; ``mode_labels`` turns it into the viewer's text.

Policies are discovered as soon as their code / model files appear:

* ``flexpilot.baselines.rules.SelfConsumptionPolicy`` and ``PriceThresholdPolicy``: classes
  constructed with ``(cfg: HouseholdConfig)`` that have ``reset(env, seed)`` and
  ``act(obs, env) -> int`` (a ``Mode``).
* ``flexpilot.baselines.lp_optimum.LPOptimumPolicy``: same contract; it plans the whole day in
  ``reset(env, seed)`` with perfect foresight.
* Optional for any policy: ``act_kwh(obs, env) -> float`` (continuous grid-side battery energy).
  If present, the episode is stepped with ``env.step_energy`` instead of ``env.step`` (mode
  "CONTINUOUS"), so the continuous LP schedule is replayed exactly.
* Q-learning: ``results/models/q_table_*.npy`` plus a loader
  ``flexpilot.agents.q_learning.load_q_policy(path) -> Policy``.
* PPO: ``results/models/ppo_*/best_model.zip`` (Stable-Baselines3, loaded on CPU).
* Behaviour cloning: ``results/models/bc_ppo/bc_only/`` and ``bc_ppo/bc_ppo_seed0/best_model.zip``.

Missing hooks or files simply mean the policy is not offered.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import importlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

from flexpilot.config import HouseholdConfig
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import Split
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import (
    CONTINUOUS_MODE,
    GRID_CHARGE_FRACTION,
    N_MODES,
    STEPS_PER_EPISODE,
    Mode,
)
from flexpilot.env.flows import FLOW_EPS_KWH
from flexpilot.env.prices import WINDOWS, buy_price, feed_in_price, window_index

MODELS_DIR = PROJECT_ROOT / "results" / "models"
RANDOM = "Random"
IDLE = "Idle (no battery)"


# ---------------------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------------------
class Policy(Protocol):
    """Anything that maps an observation to a discrete FlexHomeEnv action."""

    def reset(self, env: FlexHomeEnv, seed: int) -> None: ...

    def act(self, obs: npt.NDArray[np.float32], env: FlexHomeEnv) -> int: ...


class RandomPolicy:
    """Uniformly random action (seeded)."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, obs: npt.NDArray[np.float32], env: FlexHomeEnv) -> int:
        return int(self._rng.integers(N_MODES))


class IdlePolicy:
    """Always HOLD: equals the household without a battery (Haushalt ohne Speicher)."""

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        return None

    def act(self, obs: npt.NDArray[np.float32], env: FlexHomeEnv) -> int:
        return int(Mode.HOLD)


class SB3Policy:
    """Stable-Baselines3 model (PPO/DQN) loaded lazily on CPU, deterministic actions."""

    def __init__(self, path: Path, algo: str = "PPO") -> None:
        self.path = path
        self.algo = algo
        self._model: Any = None

    @classmethod
    def from_model(cls, model: Any) -> SB3Policy:
        """Wrap an already loaded SB3 model (no file needed)."""
        policy = cls(Path("<in-memory>"), type(model).__name__)
        policy._model = model
        return policy

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        if self._model is None:
            sb3 = importlib.import_module("stable_baselines3")
            self._model = getattr(sb3, self.algo).load(str(self.path), device="cpu")

    def act(self, obs: npt.NDArray[np.float32], env: FlexHomeEnv) -> int:
        action, _ = self._model.predict(obs, deterministic=True)
        return int(action) if np.ndim(action) == 0 else np.asarray(action, dtype=np.int64)  # Layer B: [battery, EV]


class _ResetAdapter:
    """Wraps a hook policy that may lack ``reset``."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        if hasattr(self.inner, "reset"):
            self.inner.reset(env, seed)

    def act(self, obs: npt.NDArray[np.float32], env: FlexHomeEnv) -> Any:
        action = self.inner.act(obs, env)
        return action if isinstance(action, np.ndarray) else int(action)  # Layer B: [battery mode, EV mode]

    def __getattr__(self, name: str) -> Any:
        # Optional extras of the inner policy (e.g. act_kwh, result) stay visible.
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


@dataclass(frozen=True)
class PolicySpec:
    """A policy offered in the viewer: display label and a factory for a fresh instance."""

    label: str
    factory: Callable[[HouseholdConfig], Policy]


def _hook(module: str, attr: str) -> Any | None:
    try:
        return getattr(importlib.import_module(module), attr, None)
    except ImportError:
        return None


def _shielded_sb3(path: Path, cfg: HouseholdConfig) -> Any:
    from flexpilot.agents.shield import EVSafetyShield

    return EVSafetyShield(SB3Policy(path, "PPO"), cfg)


def discover_policies_layer_b() -> dict[str, PolicySpec]:
    """Layer B (battery + EV): the household without battery, the 3 EV rules and the LP optimum."""
    ev_rules = importlib.import_module("flexpilot.baselines.ev_rules")
    lp = importlib.import_module("flexpilot.baselines.lp_optimum").LPOptimumPolicy
    specs = [PolicySpec(ev_rules.IDLE_EV_REFERENCE, lambda cfg: _ResetAdapter(ev_rules.idle_ev_reference(cfg)))]
    specs += [PolicySpec(name, lambda cfg, c=cls: _ResetAdapter(c(cfg))) for name, cls in ev_rules.EV_RULES.items()]
    models = MODELS_DIR / "bc_ppo_layer_b"  # trained by scripts/train_bc_ppo.py --config configs/bc_ppo_layer_b.yaml
    for sub, label in (("bc_only", "BC-only (Layer B)"), ("bc_ppo_seed0", "BC+PPO (Layer B, seed 0)")):
        if (models / sub / "best_model.zip").exists():
            specs.append(PolicySpec(label, lambda cfg, p=models / sub / "best_model.zip": SB3Policy(p, "PPO")))
    shield_path = models / "bc_ppo_seed0" / "best_model.zip"
    if shield_path.exists():  # the EV safety shield around BC+PPO seed 0 (lazy import: the shield imports eval.evaluate)
        specs.append(PolicySpec("BC+PPO+Shield (Layer B, seed 0)", lambda cfg, p=shield_path: _shielded_sb3(p, cfg)))
    specs.append(PolicySpec("LP optimum", lambda cfg: _ResetAdapter(lp(cfg))))
    return {s.label: s for s in specs}


def discover_policies(models_dir: str | Path = MODELS_DIR, layer: str = "A") -> dict[str, PolicySpec]:
    """All policies that can be run right now, in display order (label -> spec). ``layer="B"``: EV rules + LP."""
    if layer == "B":
        return discover_policies_layer_b()
    models_dir = Path(models_dir)
    specs = [PolicySpec(RANDOM, lambda cfg: RandomPolicy()), PolicySpec(IDLE, lambda cfg: IdlePolicy())]

    for label, module, attr in (
        ("SelfConsumption", "flexpilot.baselines.rules", "SelfConsumptionPolicy"),
        ("PriceThreshold", "flexpilot.baselines.rules", "PriceThresholdPolicy"),
    ):
        cls = _hook(module, attr)
        if cls is not None:
            specs.append(PolicySpec(label, lambda cfg, c=cls: _ResetAdapter(c(cfg))))

    loader = _hook("flexpilot.agents.q_learning", "load_q_policy")
    if loader is not None:
        for path in sorted(models_dir.glob("q_table_*.npy")):
            label = f"Q-learning ({path.stem.removeprefix('q_table_')})"
            specs.append(PolicySpec(label, lambda cfg, p=path, ld=loader: _ResetAdapter(ld(p))))

    for path in sorted(models_dir.glob("ppo_*/best_model.zip")):
        label = f"PPO ({path.parent.name.removeprefix('ppo_')})"
        specs.append(PolicySpec(label, lambda cfg, p=path: SB3Policy(p, "PPO")))

    # Behaviour cloning experiment (scripts/train_bc_ppo.py): BC-only and BC + PPO fine-tuning seed 0.
    for folder, sub, label in (
        ("bc_ppo", "bc_only", "BC-only"),
        ("bc_ppo", "bc_ppo_seed0", "BC+PPO (seed 0)"),
        ("bc_ppo_e150", "bc_only", "BC-only (150 ep)"),
        ("bc_ppo_e150", "bc_ppo_seed0", "BC+PPO (150 ep, seed 0)"),
    ):
        path = models_dir / folder / sub / "best_model.zip"
        if path.exists():
            specs.append(PolicySpec(label, lambda cfg, p=path: SB3Policy(p, "PPO")))

    lp = _hook("flexpilot.baselines.lp_optimum", "LPOptimumPolicy")
    if lp is not None:
        specs.append(PolicySpec("LP optimum", lambda cfg, c=lp: _ResetAdapter(c(cfg))))
    return {s.label: s for s in specs}


# ---------------------------------------------------------------------------------------
# Days and day profiles
# ---------------------------------------------------------------------------------------
def largest_spread_day(df: pd.DataFrame, days: list[dt.date]) -> dt.date:
    """Day with the largest max-min day-ahead price spread among ``days``."""
    sub = df[df["ts_local"].dt.date.isin(days)]
    price = sub["price_eur_kwh"].groupby(sub["ts_local"].dt.date)
    return (price.max() - price.min()).idxmax()


def day_profile(df: pd.DataFrame, date: dt.date, cfg: HouseholdConfig) -> pd.DataFrame:
    """Known inputs of one local day (24 rows): prices, §14a window, PV and load.

    Used to show the future hours faintly before they are played.
    """
    day = df[df["ts_local"].dt.date == date].sort_values("ts_utc")
    if len(day) != STEPS_PER_EPISODE:
        raise ValueError(f"{date} is not a complete 24-hour day")
    hours = day["ts_local"].dt.hour.to_numpy()
    months = day["ts_local"].dt.month.to_numpy()
    da = day["price_eur_kwh"].to_numpy(dtype=np.float64)
    win = window_index(hours, months, cfg)  # all "standard" outside the §14a active quarters
    return pd.DataFrame(
        {
            "hour": hours,
            "day_ahead_eur_kwh": da,
            "buy_price": buy_price(da, hours, months, cfg),
            "feed_in_price": feed_in_price(da, cfg),
            "window": [WINDOWS[i] for i in win],
            "pv_kw": day["pv_kw"].to_numpy(dtype=np.float64),
            "load_kw": day["load_kw"].to_numpy(dtype=np.float64),
        }
    )


def price_levels(profile: pd.DataFrame) -> list[str]:
    """Price level per hour: 'negative' (day-ahead < 0), 'cheap', 'normal' or 'expensive' (day terciles)."""
    buy = profile["buy_price"].to_numpy()
    lo, hi = np.quantile(buy, [1 / 3, 2 / 3])
    levels = []
    for b, da in zip(buy, profile["day_ahead_eur_kwh"].to_numpy(), strict=True):
        if da < 0:
            levels.append("negative")
        elif b <= lo:
            levels.append("cheap")
        elif b >= hi:
            levels.append("expensive")
        else:
            levels.append("normal")
    return levels


# ---------------------------------------------------------------------------------------
# Energy flows of one hour
# ---------------------------------------------------------------------------------------
def mode_labels(max_power_kw: float) -> dict[str, str]:
    """Readable label per ``info["mode"]`` name (grid-charge energies from the config)."""
    return {
        Mode.HOLD.name: "Hold",
        Mode.AUTO.name: "Auto (self-consumption)",
        Mode.SAVE_PV.name: "Save PV",
        Mode.GRID_HALF.name: f"Grid charge {GRID_CHARGE_FRACTION[Mode.GRID_HALF] * max_power_kw:g} kWh",
        Mode.GRID_FULL.name: f"Grid charge {GRID_CHARGE_FRACTION[Mode.GRID_FULL] * max_power_kw:g} kWh",
        CONTINUOUS_MODE: "LP schedule (continuous)",
    }


def action_label(mode: str, battery_grid_kwh: float, max_power_kw: float = 5.0) -> str:
    """Mode label plus what the battery actually did, e.g. "Auto (self-consumption) · discharging 0.4 kWh"."""
    label = mode_labels(max_power_kw).get(mode, mode)
    if battery_grid_kwh > FLOW_EPS_KWH:
        return f"{label} · charging {battery_grid_kwh:.1f} kWh"
    if battery_grid_kwh < -FLOW_EPS_KWH:
        return f"{label} · discharging {-battery_grid_kwh:.1f} kWh"
    return f"{label} · battery idle" if mode != Mode.HOLD.name else label


# ---------------------------------------------------------------------------------------
# Episode stepping
# ---------------------------------------------------------------------------------------
def make_env(df: pd.DataFrame, split: Split, cfg: HouseholdConfig, forecast_noise: float | None = None) -> FlexHomeEnv:
    """FlexHomeEnv on ``df`` with an optional forecast-noise override."""
    if forecast_noise is not None:
        cfg = dataclasses.replace(cfg, forecast_noise=float(forecast_noise))
    return FlexHomeEnv(data=df, split=split, config=cfg)


class LiveEpisode:
    """One day of one policy in FlexHomeEnv, advanced one hour per ``step()``."""

    def __init__(self, env: FlexHomeEnv, policy: Policy, date: dt.date, soc: float, seed: int) -> None:
        self.env = env
        self.policy = policy
        options: dict[str, Any] = {"date": date.isoformat(), "soc": soc}
        if env.ev_enabled:
            options["ev_soc"] = env.nominal_ev_soc(date)
        self.obs, _ = env.reset(seed=seed, options=options)
        policy.reset(env, seed)
        self.date = date
        self.start_soc = soc
        self.done = False
        self.rows: list[dict[str, Any]] = []

    @property
    def hours_played(self) -> int:
        return len(self.rows)

    def step(self) -> dict[str, Any] | None:
        """Play one hour; returns the step info (plus cumulative cost) or None when the day is over."""
        if self.done:
            return None
        if hasattr(self.policy, "act_kwh"):
            request = self.policy.act_kwh(self.obs, self.env)  # float, or (battery, EV) kWh in Layer B
            step = self.env.step_energy(*request) if isinstance(request, tuple) else self.env.step_energy(request)
            self.obs, _, terminated, truncated, info = step
        else:
            self.obs, _, terminated, truncated, info = self.env.step(self.policy.act(self.obs, self.env))
        prev = self.rows[-1]["cum_cost_eur"] if self.rows else 0.0
        row = dict(info, cum_cost_eur=prev + info["cost_eur"])
        self.rows.append(row)
        self.done = bool(terminated or truncated)
        return row

    def history(self) -> pd.DataFrame:
        """Played hours as a DataFrame (env columns plus ``cum_cost_eur``)."""
        return pd.DataFrame(self.rows)

    @property
    def soc(self) -> float:
        return self.rows[-1]["soc"] if self.rows else self.start_soc

    @property
    def cost(self) -> float:
        """Electricity bill so far (EUR), without wear and terminal value."""
        return self.rows[-1]["cum_cost_eur"] if self.rows else 0.0

    @property
    def net_cost(self) -> float:
        """Net cost so far (EUR) = -(sum of env rewards): bill + wear (+ EV shortfall), minus the terminal value at the
        end of the day. After 24 hours it equals ``net_cost_eur`` of ``evaluate`` / ``evaluate_strategy`` for that day."""
        return float(-self.env.episode_history()["reward"].sum()) if self.rows else 0.0


def run_day(env: FlexHomeEnv, policy: Policy, date: dt.date, soc: float, seed: int) -> pd.DataFrame:
    """Play a whole day and return its history (24 rows)."""
    ep = LiveEpisode(env, policy, date, soc, seed)
    while ep.step() is not None:
        pass
    return ep.history()


# ---------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------
def savings(cost_selected: float, cost_compare: float) -> tuple[float, float]:
    """Savings in EUR and in % of the compare policy's cost (abs value; NaN if it is ~0)."""
    eur = cost_compare - cost_selected
    pct = 100.0 * eur / abs(cost_compare) if abs(cost_compare) > 1e-9 else math.nan
    return eur, pct


def episode_summary(hist: pd.DataFrame, capacity_kwh: float) -> dict[str, float]:
    """Key numbers of a played day."""
    if hist.empty:
        return {"cost_eur": 0.0, "adjusted_cost_eur": 0.0, "cycles": 0.0, "kwh_bought_negative": 0.0,
                "import_kwh": 0.0, "export_kwh": 0.0, "clipped_steps": 0.0}  # fmt: skip
    neg = hist["day_ahead_eur_kwh"] < 0
    ev: dict[str, float] = {}
    if "ev_charge_kwh" in hist:  # Layer B
        ev = {"ev_charge_kwh": float(hist["ev_charge_kwh"].sum()),
              "ev_shortfall_kwh": float(hist["ev_shortfall_kwh"].sum()),
              "shield_overrides": float(hist["shield_override"].sum())}  # fmt: skip
    return {
        **ev,
        "cost_eur": float(hist["cost_eur"].sum()),
        # Bill plus wear minus the value of the energy added to the battery (= -return).
        "adjusted_cost_eur": float(-hist["reward"].sum()),
        # Equivalent full cycles: stored-energy throughput / (2 * capacity).
        "cycles": float(hist["battery_kwh"].abs().sum() / (2 * capacity_kwh)),
        "kwh_bought_negative": float(hist.loc[neg, "import_kwh"].sum()),
        "import_kwh": float(hist["import_kwh"].sum()),
        "export_kwh": float(hist["export_kwh"].sum()),
        "clipped_steps": float(hist["clipped"].sum()),
    }


def combined_history(histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack the histories of several policies with a leading ``policy`` column (for CSV export)."""
    frames = [h.assign(policy=name) for name, h in histories.items() if not h.empty]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out[["policy", *[c for c in out.columns if c != "policy"]]]
