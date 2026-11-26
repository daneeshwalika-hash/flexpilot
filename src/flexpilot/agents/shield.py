"""EV safety shield (Sicherheitsfilter): never miss the EV's departure target.

A policy wrapper (not part of the environment reward): in every hour in which the EV is home and a departure is still
ahead it checks whether the target SoC could still be reached if the EV were charged at full power in all REMAINING home
hours. If not, it overrides the EV action with FAST (the battery action is left unchanged) and flags the override in the
step info (``info["shield_override"]``).

    need_kwh         stored energy still needed to reach the target SoC
    home_hours_left  home steps before the departure, including the current one
    e_fast           stored energy of one FAST hour (wallbox power x efficiency, clipped by the free EV capacity)
    override if      need_kwh > (home_hours_left - 1) * e_fast - margin_kwh

With ``home_hours_left == 1`` (last home hour) any remaining need triggers the override. No override when the EV is away,
when no departure is ahead or when nothing is needed. In Layer A (no EV) the shield is a no-op.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from flexpilot.config import HouseholdConfig
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import EVMode
from flexpilot.eval.evaluate import as_policy

EPS = 1e-9


def must_charge_now(env: FlexHomeEnv, margin_kwh: float) -> bool:
    """The shield condition for the env's current hour (see the module docstring)."""
    ev = env.cfg.ev
    state = env.ev_state()
    departure = state["departure_hour"]
    if not state["at_home"] or departure is None or state["needed_kwh"] <= EPS:
        return False
    hours_left = departure - env.t
    room = max(0.0, (ev.soc_max - state["soc"]) * ev.capacity_kwh)
    e_fast = min(ev.charging_efficiency * ev.max_power_kw, room)
    return bool(state["needed_kwh"] > (hours_left - 1) * e_fast - margin_kwh)


class EVSafetyShield:
    """Wraps any discrete policy (``reset``/``act``); named ``<policy>+Shield`` by the callers.

    Continuous policies (``act_kwh``, the LP) are not wrapped on purpose: they always meet the target.
    """

    def __init__(self, policy: Any, cfg: HouseholdConfig, margin_kwh: float | None = None) -> None:
        self.policy = policy
        self.margin_kwh = cfg.ev.shield_margin_kwh if margin_kwh is None else margin_kwh
        self.overrides = 0

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        self.overrides = 0
        if hasattr(self.policy, "reset"):
            self.policy.reset(env, seed)

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> Any:
        action = self.policy.act(obs, env)
        if not env.ev_enabled or not must_charge_now(env, self.margin_kwh):
            return action
        action = np.array(action, dtype=np.int64)  # copy: [battery mode, EV mode]
        if action[1] != int(EVMode.FAST):  # a real override: the policy would not have charged at full power
            self.overrides += 1
            action[1] = int(EVMode.FAST)
            env.flag_shield_override()
        return action


def shielded(policy_or_path: Any, cfg: HouseholdConfig, margin_kwh: float | None = None) -> EVSafetyShield:
    """``EVSafetyShield`` around a policy object, a QLearning/SB3 model or the path to a ``.zip`` model."""
    return EVSafetyShield(as_policy(policy_or_path, cfg), cfg, margin_kwh)
