"""Rule baselines for Layer B (battery + EV). Action = (battery mode, EV mode).

In all rules the battery part is self-consumption (``Mode.AUTO``); only the EV charging differs. Same policy interface
as ``flexpilot.baselines.rules`` (``reset(env, seed)``, ``act(obs, env)``) but ``act`` returns an array
``[battery_mode, ev_mode]`` for the ``MultiDiscrete([5, 3])`` action space. The rules read only what a real home energy
management system knows: EV state (SoC, home, next departure hour) and the day-ahead prices of the whole day.

* ``EVImmediatePolicy``: FAST from arrival (or from 00:00) until the target SoC - dumb charging, what most households do.
* ``EVPVFirstPolicy``: PV_ONLY whenever the EV is home, switching to FAST in the last hours that are needed before departure.
* ``EVSmartCheapestPolicy``: FAST in the cheapest known hours (price incl. §14a grid fee) before the departure, so that the
  target is reached in time (Tibber / evcc style). The baseline to beat in Layer B.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from flexpilot.config import HouseholdConfig
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import EVMode, Mode

EPS = 1e-9


def hours_needed(needed_kwh: float, cfg: HouseholdConfig) -> int:
    """Full-power wallbox hours needed to store ``needed_kwh`` in the EV battery."""
    return math.ceil(needed_kwh / (cfg.ev.charging_efficiency * cfg.ev.max_power_kw) - EPS)


class EVRule:
    """Common base: AUTO battery (or HOLD for the no-battery reference) and an EV rule in ``ev_mode``."""

    def __init__(self, cfg: HouseholdConfig, battery_mode: Mode = Mode.AUTO) -> None:
        self.cfg = cfg
        self.battery_mode = battery_mode

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        return None

    def ev_mode(self, env: FlexHomeEnv) -> EVMode:
        raise NotImplementedError

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> npt.NDArray[np.int64]:
        return np.array([int(self.battery_mode), int(self.ev_mode(env))], dtype=np.int64)


class EVImmediatePolicy(EVRule):
    """FAST while the EV is home and below the target SoC (dumb charging)."""

    def ev_mode(self, env: FlexHomeEnv) -> EVMode:
        st = env.ev_state()
        return EVMode.FAST if st["at_home"] and st["needed_kwh"] > EPS else EVMode.OFF


class EVPVFirstPolicy(EVRule):
    """PV_ONLY when home; FAST in the last hours that are needed to reach the target before the departure."""

    def ev_mode(self, env: FlexHomeEnv) -> EVMode:
        st = env.ev_state()
        if not st["at_home"]:
            return EVMode.OFF
        dep = st["departure_hour"]
        if dep is not None and st["needed_kwh"] > EPS and dep - env.t <= hours_needed(st["needed_kwh"], self.cfg):
            return EVMode.FAST
        return EVMode.PV_ONLY


class EVSmartCheapestPolicy(EVRule):
    """FAST in the cheapest hours before the departure that still reach the target (re-planned every hour)."""

    def ev_mode(self, env: FlexHomeEnv) -> EVMode:
        st = env.ev_state()
        dep = st["departure_hour"]
        if not st["at_home"] or dep is None or st["needed_kwh"] <= EPS:
            return EVMode.OFF
        n_hours = hours_needed(st["needed_kwh"], self.cfg)
        price = env.day_inputs()["buy_price"].to_numpy()
        candidates = sorted(range(env.t, dep), key=lambda h: (price[h], h))  # home hours before the departure
        return EVMode.FAST if env.t in candidates[:n_hours] else EVMode.OFF


# Strategy names used in the brain, tables and the viewer.
EV_RULES: dict[str, type[EVRule]] = {
    "EV_Immediate": EVImmediatePolicy,
    "EV_PVFirst": EVPVFirstPolicy,
    "EV_SmartCheapest": EVSmartCheapestPolicy,
}
IDLE_EV_REFERENCE = "Idle (EV_Immediate, no battery)"


def idle_ev_reference(cfg: HouseholdConfig) -> EVImmediatePolicy:
    """EV_Immediate with an idle battery: the household without a battery."""
    return EVImmediatePolicy(cfg, Mode.HOLD)
