"""Gymnasium environment for the flexible household (MDP), Layer A: home battery only.

One episode = one local day (24 steps of 1 h from 00:00 Europe/Berlin). Each hour the agent
chooses one of 5 operating modes (Betriebsmodi, see ``Mode``); the mode turns the hour's PV and
load into a battery energy request, and a safety layer clips it to the SoC and power limits.
No mode discharges battery energy into the grid. The reward is the negative electricity bill of
the hour minus battery wear; at the last step an asymmetric terminal value (``terminal_value``)
prices the change of stored energy: a surplus is worth only what it would cost to buy at the
day's cheapest hour, a deficit costs as much as rebuying it at the day's mean price. So that
this end-of-day value is observable, the last observation entry is delta_soc = SoC now - SoC at
the episode start (range -1..1).

Observation (Beobachtung): what a real home energy system knows at the start of the hour.
Day-ahead prices are published at ~13:00 for the whole next day, so prices are KNOWN and carry
no noise; for simplicity the hours past midnight are always shown (taken from the next day's
data, padded with the last value at the end of the data). Only the PV and load look-ahead are
forecasts and get multiplicative Gaussian noise (``cfg.forecast_noise``, not on "now").

=========  ====  =====================================================  ==========================
Index      Size  Content                                                Scaling
=========  ====  =====================================================  ==========================
0          1     SoC (Ladezustand)                                      0..1
1-24       24    gross buy price now, +1 h, ..., +23 h (known, no noise)  / 0.5 EUR/kWh
25-27      3     §14a window one-hot now: low NT, standard ST, high HT  0/1
28-34      7     PV now, +1 h, ..., +6 h (future values noisy)          / kWp
35-41      7     base load now, +1 h, ..., +6 h (future values noisy)   / 5 kW
42-43      2     hour of day sin, cos                                   -1..1
44-45      2     weekday sin, cos                                       -1..1
46         1     delta_soc = SoC now - SoC at 00:00 (always last)       -1..1
=========  ====  =====================================================  ==========================

Total ``OBS_SIZE`` = 47; every entry is clipped to ±``OBS_CLIP``.

Layer B (``cfg.ev.enabled``): the electric vehicle (EV) is added to the SAME environment. With the EV disabled
(Layer A) nothing below changes (same spaces, same random numbers, same results). With the EV enabled:

* Action ``MultiDiscrete([5, 3])`` = (battery mode, EV mode). EV modes (``EVMode``): 0 OFF, 1 PV_ONLY (charge only
  from the PV surplus left after house load and battery, up to the wallbox power), 2 FAST (full wallbox power from
  any source). Clipped to the EV's free capacity; when the EV is away the EV mode is OFF. PV allocation order:
  house load -> battery (if the mode stores PV) -> EV (PV_ONLY) -> export. The battery's AUTO mode covers the house
  load only, never the EV.
* Observation: 5 entries appended after delta_soc (``OBS_SIZE_B`` = 52): EV SoC, EV at home (0/1), hours to the
  next departure / 24 (0 if none left today), energy needed to reach the target SoC (in units of EV capacity),
  delta_ev_soc = EV SoC now - EV SoC at 00:00.
* Reward: electricity bill (house + battery + EV) + battery wear, plus a shortfall penalty when the EV leaves
  below its target SoC (``shortfall_price`` per missing kWh = replacement by public fast charging; booked in the
  last step before departure), plus an asymmetric terminal value of the EV energy change (see ``terminal_value``).
  The EV cannot discharge (no V2G), so the terminal value is taken on the grid-side energy (eta = 1).
* The EV trip of a day comes from ``flexpilot.env.ev_schedule`` (deterministic per date); the trip energy is
  subtracted from the EV battery when it arrives.
"""

from __future__ import annotations

import datetime as dt
from enum import IntEnum
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import numpy.typing as npt
import pandas as pd
from gymnasium import spaces

from flexpilot.config import DEFAULT_CONFIG_PATH, HouseholdConfig, load_config
from flexpilot.data.splits import Split, load_hourly, split_days
from flexpilot.env.devices import Battery
from flexpilot.env.ev_schedule import EVDay, ev_day, nominal_ev_start_soc
from flexpilot.env.prices import WINDOWS, buy_price, feed_in_price, window_index
from flexpilot.env.safety import clip_battery_energy


class Mode(IntEnum):
    """Battery operating mode = discrete action."""

    HOLD = 0  # battery does nothing
    AUTO = 1  # self-consumption: charge PV surplus, discharge exactly the house deficit
    SAVE_PV = 2  # charge PV surplus, never discharge
    GRID_HALF = 3  # charge max(0.5 * max_power, PV surplus) from grid/PV, no discharge
    GRID_FULL = 4  # charge max(1.0 * max_power, PV surplus) from grid/PV, no discharge


class EVMode(IntEnum):
    """EV charging mode (second action component in Layer B)."""

    OFF = 0
    PV_ONLY = 1  # charge only from the PV surplus left after house load and battery
    FAST = 2  # full wallbox power from any source (PV first, rest from the grid)


N_MODES = len(Mode)
N_EV_MODES = len(EVMode)
EV_OBS_SIZE = 5
HOLD = int(Mode.HOLD)
IDLE_ACTION = HOLD  # "no battery" reference action
GRID_CHARGE_FRACTION: dict[Mode, float] = {Mode.GRID_HALF: 0.5, Mode.GRID_FULL: 1.0}  # x max_power_kw
CONTINUOUS_MODE = "CONTINUOUS"  # info["mode"] for step_energy (LP replay)
PRICE_SCALE_EUR_KWH = 0.5
LOAD_SCALE_KW = 5.0
PRICE_HORIZON_H = 23  # buy price: now + next 23 h (24 known day-ahead values)
POWER_HORIZON_H = 6  # PV and load: now + next 6 h (forecasts)
OBS_CLIP = 3.0
# SoC, prices, window one-hot, PV + load, hour sin/cos, weekday sin/cos, delta_soc
OBS_SIZE = 1 + (PRICE_HORIZON_H + 1) + len(WINDOWS) + 2 * (POWER_HORIZON_H + 1) + 2 + 2 + 1  # = 47
# Start index of each observation block (see the module docstring table).
OBS_SOC = 0
OBS_PRICE = 1
OBS_WINDOW = OBS_PRICE + PRICE_HORIZON_H + 1  # 25
OBS_PV = OBS_WINDOW + len(WINDOWS)  # 28
OBS_LOAD = OBS_PV + POWER_HORIZON_H + 1  # 35
OBS_HOUR = OBS_LOAD + POWER_HORIZON_H + 1  # 42
OBS_WEEKDAY = OBS_HOUR + 2  # 44
OBS_DELTA_SOC = OBS_WEEKDAY + 2  # 46 (last entry of Layer A)
OBS_SIZE_B = OBS_SIZE + EV_OBS_SIZE  # 52 (Layer B: EV block appended)
OBS_EV = OBS_SIZE  # 47: EV SoC, at home, hours to departure, energy needed, delta_ev_soc
STEPS_PER_EPISODE = 24
START_SOC_RANGE = (0.2, 0.8)


def mode_request(mode: int | Mode, pv_kwh: float, load_kwh: float, max_power_kw: float) -> float:
    """Grid-side battery energy (kWh, + = charge) that a mode requests for one hour.

    The request is not yet clipped to SoC / power limits; the safety layer does that and sets
    ``clipped``. AUTO discharges at most the house deficit, so battery energy never reaches the
    grid; GRID modes are capped at ``max_power_kw`` here (it is part of their definition).
    """
    mode = Mode(int(mode))
    surplus = pv_kwh - load_kwh
    if mode == Mode.HOLD:
        return 0.0
    if mode == Mode.AUTO:
        return surplus  # > 0: store surplus; < 0: cover the deficit
    if mode == Mode.SAVE_PV:
        return max(surplus, 0.0)
    target = GRID_CHARGE_FRACTION[mode] * max_power_kw
    return min(max(target, surplus), max_power_kw)


def terminal_value(delta_e_kwh: float, eta: float, p_min: float, p_mean: float) -> float:
    """Asymmetric value (EUR) of the day's change of stored energy ΔE = E_end - E_start.

    ΔE > 0: worth ΔE * η * p_min (that energy, delivered later, replaces grid energy bought at
    best at the day's minimum price). ΔE < 0: costs |ΔE| / η * p_mean (it has to be rebought
    through the charger at a typical price). Since η * p_min <= p_mean / η, buying energy just to
    hold it, or emptying the battery just before midnight, does not pay off.
    """
    if delta_e_kwh >= 0:
        return delta_e_kwh * eta * p_min
    return delta_e_kwh / eta * p_mean


class FlexHomeEnv(gym.Env[npt.NDArray[np.float32], np.int64]):
    """Household with PV, base load and a home battery under dynamic prices and §14a grid fees.

    Args:
        data: hourly table (columns of data/processed/hourly_2024_2026.parquet). If None, it is
            loaded from ``data_path`` (default: the processed parquet).
        split: which days episodes are drawn from ("train", "val", "test", "all").
        config: household config; default configs/household_default.yaml.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        data: pd.DataFrame | None = None,
        split: Split = "train",
        config: HouseholdConfig | None = None,
        data_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or load_config(DEFAULT_CONFIG_PATH)
        df = (data if data is not None else load_hourly(data_path)).sort_values("ts_utc").reset_index(drop=True)
        self.split = split
        self.days = split_days(df, split)
        if not self.days:
            raise ValueError(f"No complete days in split {split!r}")

        # Pre-compute per-hour arrays over the WHOLE table so look-ahead can cross day borders.
        local = df["ts_local"]
        hours = local.dt.hour.to_numpy()
        months = local.dt.month.to_numpy()  # §14a Modul 3 is only active in some quarters
        self._day_ahead = df["price_eur_kwh"].to_numpy(dtype=np.float64)
        self._buy = buy_price(self._day_ahead, hours, months, self.cfg)
        self._feed = feed_in_price(self._day_ahead, self.cfg)
        self._pv = df["pv_kw"].to_numpy(dtype=np.float64)
        self._load = df["load_kw"].to_numpy(dtype=np.float64)
        self._hour = hours
        self._weekday = local.dt.day_of_week.to_numpy()
        # §14a window one-hot (low/standard/high); always "standard" outside the active quarters.
        self._window = window_index(hours, months, self.cfg)
        midnight = (hours == 0) & np.isin(local.dt.date.to_numpy(), np.array(self.days, dtype=object))
        self._day_start: dict[dt.date, int] = {local.iloc[i].date(): int(i) for i in np.flatnonzero(midnight)}

        self.ev_enabled = bool(self.cfg.ev.enabled)
        if self.ev_enabled:
            self.action_space = spaces.MultiDiscrete([N_MODES, N_EV_MODES])
            self.observation_space = spaces.Box(-OBS_CLIP, OBS_CLIP, shape=(OBS_SIZE_B,), dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(N_MODES)
            self.observation_space = spaces.Box(-OBS_CLIP, OBS_CLIP, shape=(OBS_SIZE,), dtype=np.float32)
        self._shield_flag = False  # set by the safety shield (Layer B), logged in the next step's info
        self._ev_soc = 0.0
        self._ev_start_soc = 0.0
        self._ev_day: EVDay = ev_day(self.days[0], self.cfg.ev.schedule)

        self.battery = Battery.from_config(self.cfg.battery)
        self._start_idx = 0
        self._t = 0
        self._date = self.days[0]
        self._energy_start_kwh = 0.0
        self._history: list[dict[str, Any]] = []

    # ---------------------------------------------------------------------------------
    # Gymnasium API
    # ---------------------------------------------------------------------------------
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        if "date" in options:
            date = dt.date.fromisoformat(str(options["date"]))
            if date not in self._day_start:
                raise ValueError(f"{date} is not a complete day of split {self.split!r}")
        else:
            date = self.days[int(self.np_random.integers(len(self.days)))]
        soc = float(options["soc"]) if "soc" in options else float(self.np_random.uniform(*START_SOC_RANGE))
        if not self.battery.soc_min <= soc <= self.battery.soc_max:
            raise ValueError(f"start soc {soc} outside [{self.battery.soc_min}, {self.battery.soc_max}]")

        if self.ev_enabled:  # drawn after the battery SoC, so the random stream of Layer A is not touched
            ev = self.cfg.ev
            if "ev_soc" in options:
                ev_soc = float(options["ev_soc"])
            else:  # nominal start of this date + uniform noise (off-nominal mornings in training)
                noise = float(self.np_random.uniform(-ev.start_soc_noise, ev.start_soc_noise))
                ev_soc = float(np.clip(nominal_ev_start_soc(date, ev) + noise, *ev.start_soc_clip))
            if not ev.soc_min <= ev_soc <= ev.soc_max:
                raise ValueError(f"start ev soc {ev_soc} outside [{ev.soc_min}, {ev.soc_max}]")
            self._ev_soc = self._ev_start_soc = ev_soc
            self._ev_day = ev_day(date, ev.schedule)

        self._date = date
        self._start_idx = self._day_start[date]
        self._t = 0
        self.battery.soc = soc
        self._energy_start_kwh = self.battery.energy_kwh
        self._history = []
        return self._observation(), {"date": date.isoformat(), "hour": 0, "soc": soc}

    def step(
        self, action: int | np.integer | npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if self.ev_enabled:  # (battery mode, EV mode)
            action = np.asarray(action, dtype=np.int64)
            if not self.action_space.contains(action):
                raise ValueError(f"Invalid action {action!r}")
            battery_action, ev_action = int(action[0]), int(action[1])
        else:
            if not self.action_space.contains(action):
                raise ValueError(f"Invalid action {action!r}")
            battery_action, ev_action = int(action), None  # type: ignore[arg-type]
        i = self._start_idx + min(self._t, STEPS_PER_EPISODE - 1)
        # 1-hour step: kW == kWh.
        request = mode_request(battery_action, self._pv[i], self._load[i], self.battery.max_power_kw)
        return self._advance(request, battery_action, Mode(battery_action).name, ev_mode=ev_action)

    def step_energy(
        self, request_kwh: float, ev_request_kwh: float = 0.0
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        """Step with a continuous grid-side battery energy (kWh, + = charge) instead of a discrete action.

        Not part of the Gymnasium API: used to replay the continuous LP schedule through exactly the
        same physics, prices and safety layer. ``info["action"]`` is -1 and ``info["mode"]`` is
        "CONTINUOUS". In Layer B ``ev_request_kwh`` is the continuous EV charging energy (wallbox side, kWh).
        """
        return self._advance(float(request_kwh), -1, CONTINUOUS_MODE, ev_request=float(ev_request_kwh))

    def _ev_charge(
        self, pv: float, load: float, battery_grid_kwh: float, ev_mode: int | None, ev_request: float | None
    ) -> tuple[float, float]:
        """EV charging energy (wallbox side, kWh) and its PV share for this hour.

        PV goes house load -> battery -> EV (PV_ONLY) -> export. The request is clipped to the wallbox power,
        the EV's free capacity and availability (EV away: nothing).
        """
        ev = self.cfg.ev
        if not self._ev_day.at_home(self._t):
            return 0.0, 0.0
        pv_surplus = max(pv - load, 0.0)
        pv_left = pv_surplus - min(pv_surplus, max(battery_grid_kwh, 0.0))
        if ev_request is not None:
            request = ev_request
        elif ev_mode == EVMode.PV_ONLY:
            request = min(pv_left, ev.max_power_kw)
        elif ev_mode == EVMode.FAST:
            request = ev.max_power_kw
        else:
            request = 0.0
        room = max(0.0, (ev.soc_max - self._ev_soc) * ev.capacity_kwh / ev.charging_efficiency)
        kwh = min(max(request, 0.0), ev.max_power_kw, room)
        return kwh, min(kwh, pv_left)

    def _advance(
        self,
        request: float,
        action: int,
        mode: str,
        ev_mode: int | None = None,
        ev_request: float | None = None,
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if self._t >= STEPS_PER_EPISODE:
            raise RuntimeError("Episode is over; call reset()")
        i = self._start_idx + self._t
        soc_before = self.battery.soc

        energy, clipped = clip_battery_energy(request, self.battery, soc_before)
        stored_kwh, grid_side_kwh, soc = self.battery.apply(energy)

        pv, load = self._pv[i], self._load[i]
        grid = load - pv + grid_side_kwh
        ev_kwh = ev_pv_kwh = 0.0
        if self.ev_enabled:
            ev_kwh, ev_pv_kwh = self._ev_charge(pv, load, grid_side_kwh, ev_mode, ev_request)
            grid += ev_kwh
        import_kwh, export_kwh = max(0.0, grid), max(0.0, -grid)
        buy, feed = float(self._buy[i]), float(self._feed[i])
        cost = buy * import_kwh - feed * export_kwh
        wear = self.cfg.wear_cost_eur_per_kwh * abs(stored_kwh)
        reward = -cost - wear

        ev_info: dict[str, Any] = {}
        if self.ev_enabled:
            ev_info = self._ev_transition(ev_kwh, ev_pv_kwh, ev_mode)
            ev_info["ev_in_nt"] = bool(self._window[i] == WINDOWS.index("low"))  # §14a low-tariff hour
            ev_info["shield_override"] = self._shield_flag
            self._shield_flag = False
            reward -= ev_info["ev_shortfall_eur"]

        self._t += 1
        terminated = self._t >= STEPS_PER_EPISODE
        correction = 0.0
        if terminated:
            day_buy = self._buy[self._start_idx : self._start_idx + STEPS_PER_EPISODE]
            delta_e = self.battery.energy_kwh - self._energy_start_kwh
            correction = terminal_value(delta_e, self.battery.eta, float(day_buy.min()), float(day_buy.mean()))
            reward += correction
            if self.ev_enabled:
                # No V2G: the EV energy change is valued on the grid side (eta = 1): surplus at the day's minimum
                # price, deficit at its mean price.
                ev = self.cfg.ev
                delta_grid = (self._ev_soc - self._ev_start_soc) * ev.capacity_kwh / ev.charging_efficiency
                ev_corr = terminal_value(delta_grid, 1.0, float(day_buy.min()), float(day_buy.mean()))
                reward += ev_corr
                ev_info["ev_terminal_correction_eur"] = ev_corr

        info: dict[str, Any] = {
            "date": self._date.isoformat(),
            "hour": int(self._hour[i]),
            "soc": soc,
            "action": int(action),
            "mode": mode,
            "battery_kwh": stored_kwh,
            "clipped": clipped,
            "import_kwh": import_kwh,
            "export_kwh": export_kwh,
            "buy_price": buy,
            "feed_in_price": feed,
            "cost_eur": cost,
            "reward": reward,
            # Extra fields for analysis and plots.
            "soc_before": soc_before,
            "request_kwh": request,
            "battery_grid_kwh": grid_side_kwh,
            "pv_kw": float(pv),
            "load_kw": float(load),
            "day_ahead_eur_kwh": float(self._day_ahead[i]),
            "wear_eur": wear,
            "terminal_correction_eur": correction,
        }
        info.update(ev_info)
        self._history.append(info)
        return self._observation(), float(reward), terminated, False, info

    def _ev_transition(self, ev_kwh: float, ev_pv_kwh: float, ev_mode: int | None) -> dict[str, Any]:
        """Update the EV after this hour's charging; handle departure (shortfall) and arrival (trip energy)."""
        ev, day = self.cfg.ev, self._ev_day
        at_home = day.at_home(self._t)
        self._ev_soc = min(self._ev_soc + ev.charging_efficiency * ev_kwh / ev.capacity_kwh, ev.soc_max)
        t_next = self._t + 1
        shortfall_kwh = trip_used_kwh = 0.0
        departures = 0
        if day.has_trip and t_next == day.departure_hour:  # decided in the last home hour before leaving
            departures = 1
            shortfall_kwh = max(0.0, (ev.target_soc - self._ev_soc) * ev.capacity_kwh)
        if day.has_trip and t_next == day.arrival_hour:
            trip_used_kwh = min(day.trip_kwh, (self._ev_soc - ev.soc_min) * ev.capacity_kwh)
            self._ev_soc -= trip_used_kwh / ev.capacity_kwh
        return {
            "ev_action": -1 if ev_mode is None else int(ev_mode),
            "ev_mode": "CONTINUOUS" if ev_mode is None else EVMode(int(ev_mode)).name,
            "ev_at_home": at_home,
            "ev_charge_kwh": ev_kwh,
            "ev_charge_pv_kwh": ev_pv_kwh,
            "ev_charge_grid_kwh": ev_kwh - ev_pv_kwh,
            "ev_soc": self._ev_soc,
            "ev_departures": departures,
            "ev_shortfall_kwh": shortfall_kwh,
            "ev_shortfall_eur": shortfall_kwh * ev.shortfall_price_eur_per_kwh,
            "ev_trip_kwh": trip_used_kwh,
            "ev_terminal_correction_eur": 0.0,
        }

    # ---------------------------------------------------------------------------------
    # Observation and history
    # ---------------------------------------------------------------------------------
    def _lookahead(
        self, values: npt.NDArray[np.float64], idx: int, horizon: int, noisy: bool
    ) -> npt.NDArray[np.float64]:
        """Value now plus the next ``horizon`` hours, padded with the last value of the data.

        ``noisy=True`` (forecasts: PV, load): future values (not "now") get multiplicative
        Gaussian forecast noise. ``noisy=False`` (known day-ahead prices): exact values, and no
        random numbers are drawn.
        """
        rows = np.minimum(np.arange(idx, idx + horizon + 1), len(values) - 1)
        out = values[rows].copy()
        if noisy and self.cfg.forecast_noise > 0:
            out[1:] *= 1.0 + self.np_random.normal(0.0, self.cfg.forecast_noise, size=horizon)
        return out

    def _observation(self) -> npt.NDArray[np.float32]:
        # After the last step the observation describes the following hour (next day 00:00).
        idx = min(self._start_idx + self._t, len(self._buy) - 1)
        window = np.zeros(len(WINDOWS))
        window[self._window[idx]] = 1.0
        hour, weekday = self._hour[idx], self._weekday[idx]
        pv_scale = self.cfg.pv_kwp if self.cfg.pv_kwp > 0 else 1.0
        blocks = [
            [self.battery.soc],
            # Day-ahead prices are published ~13:00 the day before: known, no noise.
            self._lookahead(self._buy, idx, PRICE_HORIZON_H, noisy=False) / PRICE_SCALE_EUR_KWH,
            window,
            self._lookahead(self._pv, idx, POWER_HORIZON_H, noisy=True) / pv_scale,
            self._lookahead(self._load, idx, POWER_HORIZON_H, noisy=True) / LOAD_SCALE_KW,
            [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)],
            [np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7)],
            # Makes the terminal value observable: it depends on SoC now vs SoC at the start.
            [self.delta_soc],
        ]
        if self.ev_enabled:
            blocks.append(self._ev_observation())
        obs = np.concatenate(blocks)
        return np.clip(obs, -OBS_CLIP, OBS_CLIP).astype(np.float32)

    def _ev_observation(self) -> list[float]:
        """EV SoC, at home, hours to next departure / 24, energy needed for the target (EV-capacity units), delta_ev_soc."""
        ev, day = self.cfg.ev, self._ev_day
        t = min(self._t, STEPS_PER_EPISODE - 1)
        pending = day.has_trip and self._t < day.departure_hour  # type: ignore[operator]
        hours_to_departure = (day.departure_hour - self._t) / 24.0 if pending else 0.0  # type: ignore[operator]
        needed = max(0.0, ev.target_soc - self._ev_soc)
        return [self._ev_soc, float(day.at_home(t)), hours_to_departure, needed, self._ev_soc - self._ev_start_soc]

    # ---------------------------------------------------------------------------------
    # Read-only inputs for rule-based controllers and the LP (what a home system knows)
    # ---------------------------------------------------------------------------------
    @property
    def date(self) -> dt.date:
        """Local date of the current episode."""
        return self._date

    @property
    def t(self) -> int:
        """Steps played in the current episode (= hour index of the next step)."""
        return self._t

    @property
    def start_soc(self) -> float:
        """SoC at the start (00:00) of the current episode."""
        return self._energy_start_kwh / self.battery.capacity_kwh

    @property
    def delta_soc(self) -> float:
        """SoC now minus SoC at the episode start (-1..1); the terminal value depends on it."""
        return self.battery.soc - self.start_soc

    def flag_shield_override(self) -> None:
        """The EV safety shield overrode the EV action of the step about to be played (logged in its info)."""
        self._shield_flag = True

    def nominal_ev_soc(self, date: dt.date) -> float:
        """Evaluation EV start SoC of ``date`` (Layer B), see ``nominal_ev_start_soc``."""
        return nominal_ev_start_soc(date, self.cfg.ev)

    @property
    def ev_schedule(self) -> EVDay:
        """EV trip of the episode day (Layer B)."""
        return self._ev_day

    @property
    def ev_soc(self) -> float:
        """EV state of charge now (Layer B)."""
        return self._ev_soc

    @property
    def ev_start_soc(self) -> float:
        """EV SoC at 00:00 of the current episode (Layer B)."""
        return self._ev_start_soc

    def ev_state(self) -> dict[str, Any]:
        """What a smart charger knows now: EV SoC, at home, next departure hour (None if none left today),
        energy still needed (kWh) to reach the target SoC at that departure, target energy."""
        ev, day = self.cfg.ev, self._ev_day
        t = min(self._t, STEPS_PER_EPISODE - 1)
        pending = day.has_trip and self._t < day.departure_hour  # type: ignore[operator]
        return {
            "soc": self._ev_soc,
            "at_home": day.at_home(t),
            "departure_hour": day.departure_hour if pending else None,
            "needed_kwh": max(0.0, (ev.target_soc - self._ev_soc) * ev.capacity_kwh),
        }

    def current_inputs(self) -> dict[str, float]:
        """Measured values of the hour about to be played: PV and load (kW), SoC, buy price."""
        i = self._start_idx + min(self._t, STEPS_PER_EPISODE - 1)
        return {
            "hour": float(self._hour[i]),
            "pv_kw": float(self._pv[i]),
            "load_kw": float(self._load[i]),
            "soc": self.battery.soc,
            "buy_price": float(self._buy[i]),
        }

    def day_inputs(self) -> pd.DataFrame:
        """All 24 hours of the episode day: day-ahead, buy and feed-in prices, PV, load.

        Prices are known a day ahead (auction ~12:00, published ~13:00). PV and load are the
        realised values: rules use only the current hour, the LP (perfect foresight) uses all.
        """
        sl = slice(self._start_idx, self._start_idx + STEPS_PER_EPISODE)
        return pd.DataFrame(
            {
                "hour": self._hour[sl],
                "day_ahead_eur_kwh": self._day_ahead[sl],
                "buy_price": self._buy[sl],
                "feed_in_price": self._feed[sl],
                "pv_kw": self._pv[sl],
                "load_kw": self._load[sl],
            }
        )

    def episode_history(self) -> pd.DataFrame:
        """All step infos of the current episode as a DataFrame (battery limits in ``attrs``)."""
        df = pd.DataFrame(self._history)
        df.attrs.update(
            soc_min=self.battery.soc_min,
            soc_max=self.battery.soc_max,
            capacity_kwh=self.battery.capacity_kwh,
        )
        if self.ev_enabled:
            df.attrs.update(ev_capacity_kwh=self.cfg.ev.capacity_kwh)
        return df
