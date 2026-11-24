"""Rule-based baselines (Regelbasierte Strategien) for FlexHomeEnv-v0, built on the operating modes.

All rules share the viewer's policy interface (see ``flexpilot.app_support``): constructed with
the household config, ``reset(env, seed)`` at the start of a day and ``act(obs, env) -> int``
(a ``Mode``) every hour. They ignore the RL observation vector and read only what a real home
energy management system knows: current PV, load and SoC (``env.current_inputs()``) and the
day-ahead prices of the whole day (``env.day_inputs()``), published the day before at ~13:00.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import numpy.typing as npt

from flexpilot.config import HouseholdConfig
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import Mode


class RulePolicy:
    """Common base of the rules."""

    def __init__(self, cfg: HouseholdConfig) -> None:
        self.cfg = cfg

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        return None

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int:
        raise NotImplementedError


class IdlePolicy(RulePolicy):
    """Always HOLD: the "no battery" reference (Haushalt ohne Speicher)."""

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int:
        return int(Mode.HOLD)


class SelfConsumptionPolicy(RulePolicy):
    """Always AUTO (Eigenverbrauchsoptimierung): store PV surplus, cover the house deficit."""

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int:
        return int(Mode.AUTO)


class PriceThresholdPolicy(RulePolicy):
    """Smart price rule (Preisschwellen-Regel), the baseline the RL agent must beat.

    GRID_FULL in hours whose buy price is <= the day's 25 % quantile AND where the expected
    arbitrage margin pays for the wear: q75 * roundtrip_efficiency - price > 2 * wear_cost.
    Otherwise AUTO (self-consumption). Uses only the day-ahead prices, known since ~13:00 the day before.
    """

    def __init__(self, cfg: HouseholdConfig, low_q: float = 0.25, high_q: float = 0.75) -> None:
        super().__init__(cfg)
        self.low_q, self.high_q = low_q, high_q
        self._date: dt.date | None = None
        self._thresholds = (0.0, 0.0)

    def thresholds(self, env: FlexHomeEnv) -> tuple[float, float]:
        """(q_low, q_high) of the episode day's buy prices (cached per day)."""
        if self._date != env.date:
            buy = env.day_inputs()["buy_price"].to_numpy()
            lo, hi = np.quantile(buy, [self.low_q, self.high_q])
            self._date, self._thresholds = env.date, (float(lo), float(hi))
        return self._thresholds

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        self._date = None

    def grid_charge_worth_it(self, price: float, env: FlexHomeEnv) -> bool:
        lo, hi = self.thresholds(env)
        margin = hi * self.cfg.battery.efficiency_roundtrip - price
        return price <= lo and margin > 2 * self.cfg.wear_cost_eur_per_kwh

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int:
        price = env.current_inputs()["buy_price"]
        return int(Mode.GRID_FULL if self.grid_charge_worth_it(price, env) else Mode.AUTO)
