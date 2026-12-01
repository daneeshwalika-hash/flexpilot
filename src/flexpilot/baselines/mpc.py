"""MPC baseline (modellprädiktive Regelung): rolling-horizon LP with noisy PV/load forecasts.

Definition
----------
At every hour ``t`` of a day the controller solves the existing PuLP/HiGHS model of
``flexpilot.baselines.lp_optimum.solve_day`` over the hours ``t .. 23`` (or ``t .. t + horizon_h - 1``) and

* starts from the CURRENT real battery SoC (Layer B also the current EV SoC; EV availability, departure and
  arrival come from the day's trip, indexed with the absolute hour);
* uses the EXACT buy / feed-in prices (day-ahead prices are known since ~13:00 the day before) and the same §14a
  tariff (the prices of ``env.day_inputs()`` already contain it);
* uses the same asymmetric terminal value as the env: on ΔE = E_end - E_00:00 (change against the day's START, not
  against hour ``t``), priced with p_min / p_mean of the WHOLE day's buy prices; Layer B also the EV terminal value
  and the soft departure constraint (shortfall price), as in the perfect-foresight LP;
* uses NOISY forecasts for the future PV and load, with the same noise model, level and seeding as the agents'
  observation: multiplicative Gaussian noise ``x * (1 + N(0, cfg.forecast_noise))``, independent per hour and drawn
  anew every hour. Hours ``t+1 .. t+6`` (the agents' forecast window) are read from the observation itself, so the
  MPC sees exactly the forecast errors the agents see; hours beyond ``t+6`` (not in the observation) get fresh noise
  from the same model, from a generator seeded with the episode's reset seed (the env reseeds its noise with the same
  seed every day). The current hour's PV and load are measured, not noised. With noise 0 the forecasts are the true
  values (no random numbers are drawn).

Only the first hour of the plan is executed (receding horizon); at ``t + 1`` the model is solved again. The planned
next state is mapped to the env's discrete action exactly like the LP mode expert
(``flexpilot.agents.bc.expert_mode`` / ``expert_action_b``: the action whose next SoC - in Layer B next battery and EV
SoC - is closest). In Layer B the evaluation wraps the policy in ``EVSafetyShield`` like the other agents.

If a sub-problem has no solution (possible only in Layer B when the EV left with too little energy for its trip), the
controller falls back to AUTO (Layer B: EV FAST when at home, else OFF) and counts it in ``fallbacks``.

This is NOT the perfect-foresight optimum: the strategy is called "MPC_LP"; "LP optimum" stays the upper bound.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from flexpilot.agents.bc import expert_action_b, expert_mode
from flexpilot.baselines.lp_optimum import TIME_LIMIT_S, LPResult, solve_day
from flexpilot.config import HouseholdConfig
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import (
    LOAD_SCALE_KW,
    POWER_HORIZON_H,
    PRICE_HORIZON_H,
    STEPS_PER_EPISODE,
    WINDOWS,
    EVMode,
    Mode,
)

MPC_NAME = "MPC_LP"
# Observation layout (see FlexHomeEnv docstring): SoC, 24 prices, tariff window one-hot, PV now..+6, load now..+6, ...
PV_OBS_START = 1 + (PRICE_HORIZON_H + 1) + len(WINDOWS)
LOAD_OBS_START = PV_OBS_START + POWER_HORIZON_H + 1


def obs_forecasts(obs: npt.NDArray[np.float32], cfg: HouseholdConfig) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """(PV kW, load kW) for now, +1 h, ..., +POWER_HORIZON_H h as the agent sees them in its observation."""
    pv_scale = cfg.pv_kwp if cfg.pv_kwp > 0 else 1.0
    o = np.asarray(obs, dtype=np.float64)
    pv = o[PV_OBS_START : PV_OBS_START + POWER_HORIZON_H + 1] * pv_scale
    load = o[LOAD_OBS_START : LOAD_OBS_START + POWER_HORIZON_H + 1] * LOAD_SCALE_KW
    return pv, load


class MPCPolicy:
    """Receding-horizon LP controller (policy interface ``reset`` / ``act``; returns discrete actions).

    ``horizon_h=None`` plans to the end of the day (default); a number limits the look-ahead (the terminal value is then
    applied at the end of the shortened horizon, still against the day's start energy).
    """

    def __init__(self, cfg: HouseholdConfig, horizon_h: int | None = None, time_limit_s: float = TIME_LIMIT_S) -> None:
        if horizon_h is not None and horizon_h < 1:
            raise ValueError("horizon_h must be >= 1 or None")
        self.cfg = cfg
        self.horizon_h = horizon_h
        self.time_limit_s = time_limit_s
        self._rng = np.random.default_rng(0)
        self._day: pd.DataFrame | None = None
        self.fallbacks = 0
        self.n_solves = 0
        self.solve_seconds = 0.0
        self.last_forecast: pd.DataFrame | None = None

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        """New day: true day inputs (prices exact), noise generator seeded with the episode's reset seed."""
        self._rng = np.random.default_rng(seed)
        self._day = env.day_inputs().reset_index(drop=True)

    def forecast(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> pd.DataFrame:
        """Planning inputs for hours t .. end of horizon: exact prices, measured PV/load now, noisy forecasts later."""
        if self._day is None:
            self.reset(env, 0)
        assert self._day is not None
        t = env.t
        end = STEPS_PER_EPISODE if self.horizon_h is None else min(t + self.horizon_h, STEPS_PER_EPISODE)
        rows = self._day.iloc[t:end].copy().reset_index(drop=True)
        now = env.current_inputs()
        rows.loc[0, "pv_kw"], rows.loc[0, "load_kw"] = now["pv_kw"], now["load_kw"]  # measured
        sigma = env.cfg.forecast_noise
        n = len(rows)
        if sigma > 0 and n > 1:
            if obs is None:
                raise ValueError("MPCPolicy needs the observation for noisy forecasts")
            pv_obs, load_obs = obs_forecasts(obs, env.cfg)
            k = min(POWER_HORIZON_H, n - 1)  # future hours covered by the observation
            pv = rows["pv_kw"].to_numpy(dtype=float).copy()
            load = rows["load_kw"].to_numpy(dtype=float).copy()
            pv[1 : k + 1], load[1 : k + 1] = pv_obs[1 : k + 1], load_obs[1 : k + 1]
            far = n - 1 - k  # hours beyond the observation window: same noise model, own seeded generator
            if far > 0:
                pv[k + 1 :] *= 1.0 + self._rng.normal(0.0, sigma, size=far)
                load[k + 1 :] *= 1.0 + self._rng.normal(0.0, sigma, size=far)
            rows["pv_kw"], rows["load_kw"] = pv, load
        self.last_forecast = rows
        return rows

    def plan(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> LPResult:
        """Solve the LP from the current state over the rest of the horizon."""
        rows = self.forecast(obs, env)
        assert self._day is not None
        day_buy = self._day["buy_price"].to_numpy(dtype=float)
        kw: dict[str, Any] = dict(t0=env.t, terminal_ref_soc=env.start_soc, price_ref=(float(day_buy.min()), float(day_buy.mean())))
        if env.ev_enabled:
            kw.update(ev_cfg=env.cfg.ev, ev_day=env.ev_schedule, ev_start_soc=env.ev_soc, ev_terminal_ref_soc=env.ev_start_soc)
        start = time.perf_counter()
        try:
            return solve_day(rows, env.cfg, env.battery.soc, env.date, self.time_limit_s, **kw)
        finally:
            self.n_solves += 1
            self.solve_seconds += time.perf_counter() - start

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int | npt.NDArray[np.int64]:
        try:
            schedule = self.plan(obs, env).schedule
        except RuntimeError:
            self.fallbacks += 1
            if not env.ev_enabled:
                return int(Mode.AUTO)
            ev_mode = EVMode.FAST if env.ev_state()["at_home"] else EVMode.OFF
            return np.array([int(Mode.AUTO), int(ev_mode)], dtype=np.int64)
        next_soc = float(schedule["soc"].iloc[0])
        if env.ev_enabled:
            return expert_action_b(env, next_soc, float(schedule["ev_soc"].iloc[0]))
        return expert_mode(env, next_soc)
