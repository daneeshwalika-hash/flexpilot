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
from flexpilot.env.prices import WINDOWS, buy_price, feed_in_price, window_index
from flexpilot.env.safety import clip_battery_energy


class Mode(IntEnum):
    """Battery operating mode = discrete action."""

    HOLD = 0  # battery does nothing
    AUTO = 1  # self-consumption: charge PV surplus, discharge exactly the house deficit
    SAVE_PV = 2  # charge PV surplus, never discharge
    GRID_HALF = 3  # charge max(0.5 * max_power, PV surplus) from grid/PV, no discharge
    GRID_FULL = 4  # charge max(1.0 * max_power, PV surplus) from grid/PV, no discharge


N_MODES = len(Mode)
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
OBS_DELTA_SOC = OBS_WEEKDAY + 2  # 46 (always last)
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

        self.action_space = spaces.Discrete(N_MODES)
        self.observation_space = spaces.Box(-OBS_CLIP, OBS_CLIP, shape=(OBS_SIZE,), dtype=np.float32)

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

        self._date = date
        self._start_idx = self._day_start[date]
        self._t = 0
        self.battery.soc = soc
        self._energy_start_kwh = self.battery.energy_kwh
        self._history = []
        return self._observation(), {"date": date.isoformat(), "hour": 0, "soc": soc}

    def step(self, action: int | np.integer) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}")
        i = self._start_idx + min(self._t, STEPS_PER_EPISODE - 1)
        # 1-hour step: kW == kWh.
        request = mode_request(int(action), self._pv[i], self._load[i], self.battery.max_power_kw)
        return self._advance(request, int(action), Mode(int(action)).name)

    def step_energy(self, request_kwh: float) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        """Step with a continuous grid-side battery energy (kWh, + = charge) instead of a discrete action.

        Not part of the Gymnasium API: used to replay the continuous LP schedule through exactly the
        same physics, prices and safety layer. ``info["action"]`` is -1 and ``info["mode"]`` is
        "CONTINUOUS".
        """
        return self._advance(float(request_kwh), -1, CONTINUOUS_MODE)

    def _advance(
        self, request: float, action: int, mode: str
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if self._t >= STEPS_PER_EPISODE:
            raise RuntimeError("Episode is over; call reset()")
        i = self._start_idx + self._t
        soc_before = self.battery.soc

        energy, clipped = clip_battery_energy(request, self.battery, soc_before)
        stored_kwh, grid_side_kwh, soc = self.battery.apply(energy)

        pv, load = self._pv[i], self._load[i]
        grid = load - pv + grid_side_kwh
        import_kwh, export_kwh = max(0.0, grid), max(0.0, -grid)
        buy, feed = float(self._buy[i]), float(self._feed[i])
        cost = buy * import_kwh - feed * export_kwh
        wear = self.cfg.wear_cost_eur_per_kwh * abs(stored_kwh)
        reward = -cost - wear

        self._t += 1
        terminated = self._t >= STEPS_PER_EPISODE
        correction = 0.0
        if terminated:
            day_buy = self._buy[self._start_idx : self._start_idx + STEPS_PER_EPISODE]
            delta_e = self.battery.energy_kwh - self._energy_start_kwh
            correction = terminal_value(delta_e, self.battery.eta, float(day_buy.min()), float(day_buy.mean()))
            reward += correction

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
        self._history.append(info)
        return self._observation(), float(reward), terminated, False, info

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
        obs = np.concatenate(
            [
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
        )
        return np.clip(obs, -OBS_CLIP, OBS_CLIP).astype(np.float32)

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
        return df
