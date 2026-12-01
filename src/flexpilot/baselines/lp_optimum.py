"""Perfect-foresight optimum (Optimum mit perfekter Voraussicht) for one day, solved with PuLP + HiGHS.

The model uses exactly the env's economics: same buy / feed-in prices, battery efficiencies,
SoC and power limits, wear cost on the stored-energy change and the same asymmetric terminal
value ``flexpilot.env.flex_home_env.terminal_value``. With ΔE = E_24 - E_0 = surplus - deficit
(both >= 0) it minimises

    sum_t (buy_t * import_t - feed_t * export_t + wear * |stored_t|)
        - (η * p_min * surplus - deficit / η * p_mean)

which is exactly the negative episode return of FlexHomeEnv. Like the env's modes, the battery
never discharges into the grid (discharge_t <= house deficit_t), but it may charge from PV or
grid at any continuous rate up to max power.

Layer B (EV): continuous EV charging power 0..wallbox power in the hours the EV is home, EV energy dynamics
(charging efficiency, trip energy subtracted on arrival), a soft departure constraint (shortfall variable x
shortfall price) and the same asymmetric terminal value of the EV energy change as the env (grid-side, no V2G).
The continuous EV power (the env only has OFF / PV_ONLY / FAST) is a RELAXATION, so the Layer B LP is still a
valid upper bound for the discrete modes.

UPPER BOUND, NOT ACHIEVABLE IN REALITY: the battery energy is continuous (the agent only has 5
modes) and PV, load and prices of the whole day are known perfectly in advance. Real
controllers, rules and RL agents can approach this value but never beat it.

Binary variables keep the model faithful to the env: per hour the battery either charges or
discharges and the house either imports or exports (otherwise the relaxation could import and
export at once when the buy price is below the feed-in price and make an unbounded "profit"),
and ΔE is either a surplus or a deficit. The terminal value is concave anyway whenever
η * p_min <= p_mean / η (always, except on days with extremely negative prices all day); the
binary makes it exact on every day. So strictly it is a small MILP (49 binaries); HiGHS solves a
day in well under a second. Time limit: 10 s per day.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
import pulp

from flexpilot.config import EVConfig, HouseholdConfig
from flexpilot.env import FlexHomeEnv
from flexpilot.env.ev_schedule import EVDay
from flexpilot.env.flex_home_env import CONTINUOUS_MODE, Mode, terminal_value
from flexpilot.env.safety import clip_battery_energy

TIME_LIMIT_S = 10.0
SNAP_KWH = 1e-6  # LP values this close to zero / a limit are snapped before replay


@dataclass(frozen=True)
class LPResult:
    """Optimal day: ``cost_eur`` = electricity bill, ``objective_eur`` = bill + wear - terminal value."""

    cost_eur: float
    objective_eur: float
    schedule: pd.DataFrame  # same columns as FlexHomeEnv.episode_history()
    status: str


def solve_day(
    day: pd.DataFrame,
    cfg: HouseholdConfig,
    start_soc: float,
    date: dt.date | str = "",
    time_limit_s: float = TIME_LIMIT_S,
    ev_cfg: EVConfig | None = None,
    ev_day: EVDay | None = None,
    ev_start_soc: float = 0.5,
    battery_grid_charge: bool = True,
    *,
    t0: int = 0,
    terminal_ref_soc: float | None = None,
    ev_terminal_ref_soc: float | None = None,
    price_ref: tuple[float, float] | None = None,
) -> LPResult:
    """Solve one day with perfect foresight (or, with ``t0`` > 0, the rest of a day from hour ``t0``).

    Args:
        day: 24 rows with hour, day_ahead_eur_kwh, buy_price, feed_in_price, pv_kw, load_kw
            (as returned by ``FlexHomeEnv.day_inputs()``).
        cfg: household config (battery limits, wear cost).
        start_soc: SoC at 00:00.
        ev_cfg, ev_day, ev_start_soc: Layer B only (EV config, the day's trip and the EV SoC at 00:00).
        battery_grid_charge: False = the battery may only charge from PV surplus (variant "LP_no_batt_grid" used to
            split the headroom into a battery-arbitrage part and an EV/coordination part).
        t0: hour of the day of the first row of ``day`` (rolling horizon, ``flexpilot.baselines.mpc``); the EV schedule
            is indexed with the absolute hour ``t0 + t``. ``start_soc`` / ``ev_start_soc`` are then the SoCs at ``t0``.
        terminal_ref_soc, ev_terminal_ref_soc: SoC at 00:00 of the day; the terminal value is taken on the change
            relative to it, as in the env (default: the start SoC of ``day``, i.e. the whole-day case).
        price_ref: (p_min, p_mean) of the whole day's buy prices for the terminal value (default: from ``day``).
    The defaults reproduce the whole-day optimum exactly.
    """
    b = cfg.battery
    n = len(day)
    eta = math.sqrt(b.efficiency_roundtrip)
    cap, p_max = b.capacity_kwh, b.max_power_kw  # 1-hour steps: kW == kWh
    buy = day["buy_price"].to_numpy(dtype=float)
    feed = day["feed_in_price"].to_numpy(dtype=float)
    pv = day["pv_kw"].to_numpy(dtype=float)
    load = day["load_kw"].to_numpy(dtype=float)
    p_min, p_mean = price_ref if price_ref is not None else (float(buy.min()), float(buy.mean()))
    e0 = start_soc * cap
    e_ref = (start_soc if terminal_ref_soc is None else terminal_ref_soc) * cap
    e_range = (b.soc_max - b.soc_min) * cap

    prob = pulp.LpProblem("flexpilot_day", pulp.LpMinimize)
    T = range(n)
    ch = [
        prob.add_variable(f"charge_{t}", lowBound=0, upBound=p_max if battery_grid_charge else min(p_max, max(pv[t] - load[t], 0.0)))
        for t in T
    ]  # without grid charging the battery charge is capped by the PV surplus of the hour
    # No battery energy into the grid: discharge at most the house deficit.
    dis = [prob.add_variable(f"discharge_{t}", lowBound=0, upBound=min(p_max, max(load[t] - pv[t], 0.0))) for t in T]
    imp = [prob.add_variable(f"import_{t}", lowBound=0) for t in T]
    exp = [prob.add_variable(f"export_{t}", lowBound=0) for t in T]
    is_ch = [prob.add_variable(f"is_charging_{t}", lowBound=0, upBound=1, cat="Binary") for t in T]
    is_imp = [prob.add_variable(f"is_importing_{t}", lowBound=0, upBound=1, cat="Binary") for t in T]
    energy = [prob.add_variable(f"energy_{t}", lowBound=b.soc_min * cap, upBound=b.soc_max * cap) for t in range(n + 1)]
    surplus = prob.add_variable("delta_e_surplus", lowBound=0, upBound=e_range)
    deficit = prob.add_variable("delta_e_deficit", lowBound=0, upBound=e_range)
    is_surplus = prob.add_variable("is_surplus", lowBound=0, upBound=1, cat="Binary")

    use_ev = ev_cfg is not None and ev_cfg.enabled
    ev_kw: list[float] = [0.0] * n
    evc: list[pulp.LpVariable] = []
    if use_ev:
        assert ev_cfg is not None and ev_day is not None
        p_ev, eta_ev, cap_ev = ev_cfg.max_power_kw, ev_cfg.charging_efficiency, ev_cfg.capacity_kwh
        ev_range = (ev_cfg.soc_max - ev_cfg.soc_min) * cap_ev
        ev_kw = [p_ev] * n
        evc = [prob.add_variable(f"ev_charge_{t}", lowBound=0, upBound=p_ev if ev_day.at_home(t0 + t) else 0.0) for t in T]
        e_ev = [prob.add_variable(f"ev_energy_{t}", lowBound=ev_cfg.soc_min * cap_ev, upBound=ev_cfg.soc_max * cap_ev)
                for t in range(n + 1)]  # fmt: skip
        ev_surplus = prob.add_variable("ev_delta_e_surplus", lowBound=0, upBound=ev_range)
        ev_deficit = prob.add_variable("ev_delta_e_deficit", lowBound=0, upBound=ev_range)
        is_ev_surplus = prob.add_variable("is_ev_surplus", lowBound=0, upBound=1, cat="Binary")
        shortfall = prob.add_variable("ev_shortfall_kwh", lowBound=0)
        prob += e_ev[0] == ev_start_soc * cap_ev
        for t in T:
            trip = ev_day.trip_kwh if (ev_day.has_trip and t0 + t + 1 == ev_day.arrival_hour) else 0.0
            prob += e_ev[t + 1] == e_ev[t] + eta_ev * evc[t] - trip
        dep = ev_day.departure_hour - t0 if ev_day.has_trip else None  # type: ignore[operator]
        if dep is not None and 0 < dep <= n:  # departure still ahead and inside the horizon
            prob += shortfall >= ev_cfg.target_soc * cap_ev - e_ev[dep]
        ev_ref = (ev_start_soc if ev_terminal_ref_soc is None else ev_terminal_ref_soc) * cap_ev
        prob += e_ev[n] - ev_ref == ev_surplus - ev_deficit
        prob += ev_surplus <= ev_range * is_ev_surplus
        prob += ev_deficit <= ev_range * (1 - is_ev_surplus)

    prob += energy[0] == e0
    for t in T:
        # energy balance at the meter (+ EV charging in Layer B)
        prob += imp[t] - exp[t] == load[t] - pv[t] + ch[t] - dis[t] + (evc[t] if use_ev else 0.0)
        prob += energy[t + 1] == energy[t] + eta * ch[t] - (1 / eta) * dis[t]
        prob += ch[t] <= p_max * is_ch[t]
        prob += dis[t] <= p_max * (1 - is_ch[t])
        big_m_imp = max(load[t] - pv[t], 0.0) + p_max + ev_kw[t] + 1.0
        big_m_exp = max(pv[t] - load[t], 0.0) + p_max + 1.0
        prob += imp[t] <= big_m_imp * is_imp[t]
        prob += exp[t] <= big_m_exp * (1 - is_imp[t])
    prob += energy[n] - e_ref == surplus - deficit
    prob += surplus <= e_range * is_surplus
    prob += deficit <= e_range * (1 - is_surplus)

    bill = pulp.lpSum(buy[t] * imp[t] - feed[t] * exp[t] for t in T)
    wear = cfg.wear_cost_eur_per_kwh * pulp.lpSum(eta * ch[t] + (1 / eta) * dis[t] for t in T)
    terminal = eta * p_min * surplus - (p_mean / eta) * deficit  # = terminal_value(ΔE, ...)
    objective = bill + wear - terminal
    if use_ev:
        # EV: shortfall penalty and the env's asymmetric terminal value on the grid-side energy (eta = 1).
        ev_terminal = (p_min * ev_surplus - p_mean * ev_deficit) / eta_ev
        objective = objective + ev_cfg.shortfall_price_eur_per_kwh * shortfall - ev_terminal
    prob += objective

    stats = prob.solve(pulp.HiGHS(msg=False, timeLimit=time_limit_s))
    # "Optimal", or e.g. a time-limit status with the best solution found so far.
    status = str(stats.status_str)
    if not stats.has_solution:
        raise RuntimeError(f"LP for {date} has no solution: {status}")

    c = np.array([v.value() for v in ch], dtype=float)
    d = np.array([v.value() for v in dis], dtype=float)
    ev_energy = np.array([v.value() for v in evc], dtype=float) if use_ev else None
    schedule = _schedule(day, cfg, start_soc, c - d, str(date), ev_energy, ev_cfg if use_ev else None, ev_day,
                         ev_start_soc, t0=t0, terminal_ref_soc=terminal_ref_soc, ev_terminal_ref_soc=ev_terminal_ref_soc,
                         price_ref=(p_min, p_mean))  # fmt: skip
    objective = float(pulp.value(prob.objective)) if use_ev else float(-schedule["reward"].sum())
    return LPResult(
        cost_eur=float(schedule["cost_eur"].sum()),
        objective_eur=objective,
        schedule=schedule,
        status=status,
    )


def _schedule(
    day: pd.DataFrame,
    cfg: HouseholdConfig,
    start_soc: float,
    battery_grid: npt.NDArray[np.float64],
    date: str,
    ev_kwh: npt.NDArray[np.float64] | None = None,
    ev_cfg: EVConfig | None = None,
    ev_day: EVDay | None = None,
    ev_start_soc: float = 0.5,
    *,
    t0: int = 0,
    terminal_ref_soc: float | None = None,
    ev_terminal_ref_soc: float | None = None,
    price_ref: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Rebuild the hourly history (episode_history() columns) from the LP's battery energies (keywords: see solve_day)."""
    b = cfg.battery
    eta = math.sqrt(b.efficiency_roundtrip)
    battery_grid = np.where(np.abs(battery_grid) < SNAP_KWH, 0.0, battery_grid)
    stored = np.where(battery_grid >= 0, eta * battery_grid, battery_grid / eta)
    energy = np.clip(start_soc * b.capacity_kwh + np.concatenate([[0.0], np.cumsum(stored)]),
                     b.soc_min * b.capacity_kwh, b.soc_max * b.capacity_kwh)  # fmt: skip
    soc = energy / b.capacity_kwh
    grid = day["load_kw"].to_numpy() - day["pv_kw"].to_numpy() + battery_grid
    if ev_kwh is not None:
        ev_kwh = np.where(np.abs(ev_kwh) < SNAP_KWH, 0.0, ev_kwh)
        grid = grid + ev_kwh
    import_kwh, export_kwh = np.maximum(grid, 0.0), np.maximum(-grid, 0.0)
    buy, feed = day["buy_price"].to_numpy(), day["feed_in_price"].to_numpy()
    p_min, p_mean = price_ref if price_ref is not None else (float(buy.min()), float(buy.mean()))
    e_ref = (start_soc if terminal_ref_soc is None else terminal_ref_soc) * b.capacity_kwh
    cost = buy * import_kwh - feed * export_kwh
    wear = cfg.wear_cost_eur_per_kwh * np.abs(stored)
    correction = np.zeros(len(day))
    correction[-1] = terminal_value(float(energy[-1] - e_ref), eta, p_min, p_mean)
    out = pd.DataFrame(
        {
            "date": date,
            "hour": day["hour"].to_numpy(),
            "soc": soc[1:],
            "action": -1,  # continuous
            "mode": CONTINUOUS_MODE,
            "battery_kwh": stored,
            "clipped": False,
            "import_kwh": import_kwh,
            "export_kwh": export_kwh,
            "buy_price": buy,
            "feed_in_price": feed,
            "cost_eur": cost,
            "reward": -cost - wear + correction,
            "soc_before": soc[:-1],
            "request_kwh": battery_grid,
            "battery_grid_kwh": battery_grid,
            "pv_kw": day["pv_kw"].to_numpy(),
            "load_kw": day["load_kw"].to_numpy(),
            "day_ahead_eur_kwh": day["day_ahead_eur_kwh"].to_numpy(),
            "wear_eur": wear,
            "terminal_correction_eur": correction,
        }
    )
    if ev_kwh is not None and ev_cfg is not None and ev_day is not None:
        out["ev_charge_kwh"] = ev_kwh
        soc_ev = [ev_start_soc]
        for t in range(len(day)):
            soc = soc_ev[-1] + ev_cfg.charging_efficiency * ev_kwh[t] / ev_cfg.capacity_kwh
            if ev_day.has_trip and t0 + t + 1 == ev_day.arrival_hour:
                soc -= ev_day.trip_kwh / ev_cfg.capacity_kwh
            soc_ev.append(soc)
        out["ev_soc"] = soc_ev[1:]
        out["ev_at_home"] = [ev_day.at_home(t0 + t) for t in range(len(day))]
        shortfall = np.zeros(len(day))
        dep = ev_day.departure_hour - t0 if ev_day.has_trip else None  # type: ignore[operator]
        if dep is not None and 0 < dep <= len(day):
            shortfall[dep - 1] = max(0.0, (ev_cfg.target_soc - soc_ev[dep]) * ev_cfg.capacity_kwh)
        out["ev_shortfall_kwh"] = shortfall
        ev_ref = ev_start_soc if ev_terminal_ref_soc is None else ev_terminal_ref_soc
        ev_delta_grid = (soc_ev[-1] - ev_ref) * ev_cfg.capacity_kwh / ev_cfg.charging_efficiency
        ev_corr = np.zeros(len(day))
        ev_corr[-1] = terminal_value(ev_delta_grid, 1.0, p_min, p_mean)
        out["ev_terminal_correction_eur"] = ev_corr
        out["reward"] = out["reward"] - shortfall * ev_cfg.shortfall_price_eur_per_kwh + ev_corr
    out.attrs.update(soc_min=b.soc_min, soc_max=b.soc_max, capacity_kwh=b.capacity_kwh)
    return out


def solve_env_day(env: FlexHomeEnv, start_soc: float | None = None, battery_grid_charge: bool = True) -> LPResult:
    """Solve the env's current episode day (call right after ``env.reset``)."""
    soc = env.battery.soc if start_soc is None else start_soc
    if env.ev_enabled:
        return solve_day(env.day_inputs(), env.cfg, soc, env.date, ev_cfg=env.cfg.ev, ev_day=env.ev_schedule,
                         ev_start_soc=env.ev_soc, battery_grid_charge=battery_grid_charge)  # fmt: skip
    return solve_day(env.day_inputs(), env.cfg, soc, env.date, battery_grid_charge=battery_grid_charge)


class LPOptimumPolicy:
    """The LP schedule as a policy (viewer interface): plans the whole day in ``reset``.

    ``act_kwh`` returns the continuous energy for ``env.step_energy`` (exact replay of the LP);
    ``act`` maps the planned energy to the closest mode for consumers that only support ``env.step``.
    """

    def __init__(self, cfg: HouseholdConfig, battery_grid_charge: bool = True) -> None:
        self.cfg = cfg
        self.battery_grid_charge = battery_grid_charge
        self.result: LPResult | None = None

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        self.result = solve_env_day(env, battery_grid_charge=self.battery_grid_charge)

    def _planned(self, env: FlexHomeEnv) -> float:
        if self.result is None or self.result.schedule["date"].iloc[0] != env.date.isoformat():
            self.reset(env, 0)
        assert self.result is not None
        return float(self.result.schedule["battery_grid_kwh"].iloc[env.t])

    def act_kwh(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> float | tuple[float, float]:
        request = self._planned(env)
        # Remove solver round-off at the SoC limits so the safety layer does not flag a clip.
        feasible, _ = clip_battery_energy(request, env.battery, env.battery.soc)
        battery = feasible if abs(feasible - request) < SNAP_KWH else request
        if not env.ev_enabled:
            return battery
        assert self.result is not None
        return battery, float(self.result.schedule["ev_charge_kwh"].iloc[env.t])  # Layer B: (battery, EV) kWh

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int | npt.NDArray[np.int64]:
        battery_mode = self._battery_mode(env)
        if not env.ev_enabled:
            return battery_mode
        assert self.result is not None
        ev = float(self.result.schedule["ev_charge_kwh"].iloc[env.t])  # closest EV mode of the planned energy
        ev_mode = 0 if ev <= SNAP_KWH else (2 if ev >= 0.5 * self.cfg.ev.max_power_kw else 1)
        return np.array([battery_mode, ev_mode], dtype=np.int64)

    def _battery_mode(self, env: FlexHomeEnv) -> int:
        planned = self._planned(env)
        now = env.current_inputs()
        surplus = max(now["pv_kw"] - now["load_kw"], 0.0)
        if planned < -SNAP_KWH:
            return int(Mode.AUTO)
        if planned <= SNAP_KWH:
            return int(Mode.HOLD)
        if planned <= surplus + SNAP_KWH:
            return int(Mode.SAVE_PV)
        return int(Mode.GRID_FULL if planned > 0.75 * self.cfg.battery.max_power_kw else Mode.GRID_HALF)
