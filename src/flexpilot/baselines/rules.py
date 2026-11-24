"""Rule-based charging baselines (Regelbasierte Strategien) for FlexHomeEnv-v0.

All rules share the viewer's policy interface (see ``flexpilot.app_support``):
constructed with the household config, ``reset(env, seed)`` at the start of a day and
``act(obs, env) -> int`` every hour. They ignore the RL observation vector and read only what a
real home energy management system knows: the current PV power, load and SoC
(``env.current_inputs()``) and the day-ahead prices of the whole day (``env.day_inputs()``),
which are published the day before at about 13:00.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import numpy.typing as npt

from flexpilot.config import HouseholdConfig
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import ACTION_FRACTIONS, IDLE_ACTION

CHARGE_FULL = len(ACTION_FRACTIONS) - 1
DISCHARGE_FULL = 0
FLAT_PRICE_EPS = 1e-9  # EUR/kWh: quantile spread below this counts as a flat-price day


class RulePolicy:
    """Common base: action levels in kWh (grid side) for a 1-hour step."""

    def __init__(self, cfg: HouseholdConfig) -> None:
        self.cfg = cfg
        self.levels_kwh = np.array(ACTION_FRACTIONS) * cfg.battery.max_power_kw

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        return None

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int:
        raise NotImplementedError


class IdlePolicy(RulePolicy):
    """Never uses the battery: the "no battery" reference (Haushalt ohne Speicher)."""

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int:
        return IDLE_ACTION


class SelfConsumptionPolicy(RulePolicy):
    """Eigenverbrauchsoptimierung: store PV surplus, cover deficits from the battery.

    PV surplus: charge with the largest level that does not exceed the surplus (so the battery is
    never charged from the grid). Deficit: discharge with the level closest to the deficit
    (ties go to the smaller level). Otherwise idle.
    """

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int:
        now = env.current_inputs()
        net = now["pv_kw"] - now["load_kw"]  # 1-hour step: kW == kWh
        if net > 0:
            feasible = np.flatnonzero((self.levels_kwh >= 0) & (self.levels_kwh <= net + 1e-12))
            return int(feasible[np.argmax(self.levels_kwh[feasible])])
        if net < 0:
            deficit = -net
            candidates = np.flatnonzero(self.levels_kwh <= 0)
            distance = np.abs(-self.levels_kwh[candidates] - deficit)
            # Smallest distance; among ties the smallest discharge (largest level value).
            order = np.lexsort((-self.levels_kwh[candidates], distance))
            return int(candidates[order[0]])
        return IDLE_ACTION


class PriceThresholdPolicy(RulePolicy):
    """Preisschwellen-Strategie: charge full in the cheapest quarter of the day, discharge full in the dearest.

    Thresholds are the 25 % and 75 % quantiles of the day's buy prices. On a flat-price day
    (quantiles equal) the rule stays idle instead of charging and discharging pointlessly.
    """

    def __init__(self, cfg: HouseholdConfig, low_q: float = 0.25, high_q: float = 0.75) -> None:
        super().__init__(cfg)
        self.low_q, self.high_q = low_q, high_q
        self._date: dt.date | None = None
        self._thresholds = (0.0, 0.0)

    def thresholds(self, env: FlexHomeEnv) -> tuple[float, float]:
        """(low, high) buy-price thresholds of the episode day (cached per day)."""
        if self._date != env.date:
            buy = env.day_inputs()["buy_price"].to_numpy()
            lo, hi = np.quantile(buy, [self.low_q, self.high_q])
            self._date, self._thresholds = env.date, (float(lo), float(hi))
        return self._thresholds

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        self._date = None

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int:
        lo, hi = self.thresholds(env)
        if hi - lo < FLAT_PRICE_EPS:
            return IDLE_ACTION
        price = env.current_inputs()["buy_price"]
        if price <= lo:
            return CHARGE_FULL
        if price >= hi:
            return DISCHARGE_FULL
        return IDLE_ACTION
