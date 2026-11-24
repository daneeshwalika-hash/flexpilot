"""Gymnasium environment for the flexible household (MDP), Layer A: home battery only.

One episode = one local day (24 steps of 1 h from 00:00 Europe/Berlin). Each hour the agent
chooses one of 5 battery energies; a safety layer clips it to the feasible range. The reward is
the negative electricity bill of the hour minus battery wear; at the last step a terminal
correction values the change of stored energy at the day's mean buy price.
"""

from __future__ import annotations

import datetime as dt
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

ACTION_FRACTIONS: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)  # x max_power_kw, negative = discharge
IDLE_ACTION = 2
PRICE_SCALE_EUR_KWH = 0.5
LOAD_SCALE_KW = 5.0
PRICE_HORIZON_H = 12  # buy price: now + next 12 h
POWER_HORIZON_H = 6  # PV and load: now + next 6 h
OBS_CLIP = 3.0
OBS_SIZE = 1 + (PRICE_HORIZON_H + 1) + len(WINDOWS) + 2 * (POWER_HORIZON_H + 1) + 2 + 2  # = 35
STEPS_PER_EPISODE = 24
START_SOC_RANGE = (0.2, 0.8)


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
        self._day_ahead = df["price_eur_kwh"].to_numpy(dtype=np.float64)
        self._buy = buy_price(self._day_ahead, hours, self.cfg)
        self._feed = feed_in_price(self._day_ahead, self.cfg)
        self._pv = df["pv_kw"].to_numpy(dtype=np.float64)
        self._load = df["load_kw"].to_numpy(dtype=np.float64)
        self._hour = hours
        self._weekday = local.dt.day_of_week.to_numpy()
        self._window = window_index(hours, self.cfg)
        midnight = (hours == 0) & np.isin(local.dt.date.to_numpy(), np.array(self.days, dtype=object))
        self._day_start: dict[dt.date, int] = {local.iloc[i].date(): int(i) for i in np.flatnonzero(midnight)}

        self.action_space = spaces.Discrete(len(ACTION_FRACTIONS))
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
        request = ACTION_FRACTIONS[int(action)] * self.battery.max_power_kw  # 1-hour step: kW == kWh
        return self._advance(request, int(action))

    def step_energy(self, request_kwh: float) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        """Step with a continuous grid-side battery energy (kWh, + = charge) instead of a discrete action.

        Not part of the Gymnasium API: used to replay the continuous LP schedule through exactly the
        same physics, prices and safety layer. ``info["action"]`` is -1.
        """
        return self._advance(float(request_kwh), -1)

    def _advance(
        self, request: float, action: int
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
            day_mean_buy = float(self._buy[self._start_idx : self._start_idx + STEPS_PER_EPISODE].mean())
            correction = (self.battery.energy_kwh - self._energy_start_kwh) * day_mean_buy
            reward += correction

        info: dict[str, Any] = {
            "date": self._date.isoformat(),
            "hour": int(self._hour[i]),
            "soc": soc,
            "action": int(action),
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
    def _lookahead(self, values: npt.NDArray[np.float64], idx: int, horizon: int) -> npt.NDArray[np.float64]:
        """Value now plus the next ``horizon`` hours, padded with the last value of the data.

        Future values (not "now") get multiplicative Gaussian forecast noise.
        """
        rows = np.minimum(np.arange(idx, idx + horizon + 1), len(values) - 1)
        out = values[rows].copy()
        if self.cfg.forecast_noise > 0:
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
                self._lookahead(self._buy, idx, PRICE_HORIZON_H) / PRICE_SCALE_EUR_KWH,
                window,
                self._lookahead(self._pv, idx, POWER_HORIZON_H) / pv_scale,
                self._lookahead(self._load, idx, POWER_HORIZON_H) / LOAD_SCALE_KW,
                [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)],
                [np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7)],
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
