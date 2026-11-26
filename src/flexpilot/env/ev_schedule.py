"""Random EV trips (Layer B), deterministic per date.

One day has at most one trip. The EV is away in the hourly steps ``departure_hour`` ... ``arrival_hour - 1``
(it can only charge in steps where it is home); the trip energy is subtracted when it arrives.

* Weekdays: departure 6-8 h, arrival 17-19 h, trip energy ~ N(7.2, 2.0) kWh clipped to [3, 15].
* Weekends: with probability 0.5 one trip (departure 10-12 h, arrival 15-17 h, ~ N(10, 3) kWh), else home all day.

All numbers come from ``EVSchedule`` in the config. The random numbers depend only on (base seed, date), so the
same date always gives the same trip, independent of the environment's own random stream.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

from flexpilot.config import EVConfig, EVSchedule


@dataclass(frozen=True)
class EVDay:
    """The EV's trip on one day. ``departure_hour`` / ``arrival_hour`` are None on a day without a trip."""

    date: dt.date
    departure_hour: int | None
    arrival_hour: int | None
    trip_kwh: float

    @property
    def has_trip(self) -> bool:
        return self.departure_hour is not None

    def at_home(self, hour: int) -> bool:
        """Is the EV home (and plugged in) during the hourly step starting at ``hour``?"""
        return not (self.has_trip and self.departure_hour <= hour < self.arrival_hour)  # type: ignore[operator]


def nominal_ev_start_soc(date: dt.date, ev: EVConfig) -> float:
    """EV SoC at 00:00 of ``date``: the target SoC minus what yesterday's trip used (target if it had no trip).

    Consistent with the rules: a car that left at the target SoC and drove yesterday's trip is back with that energy
    missing, so the day's charging only has to replace the trip energy (no artificial surplus or deficit).
    """
    prev = ev_day(date - dt.timedelta(days=1), ev.schedule)
    soc = ev.target_soc - prev.trip_kwh / ev.capacity_kwh if prev.has_trip else ev.target_soc
    return float(np.clip(soc, *ev.start_soc_clip))


def ev_day(date: dt.date, schedule: EVSchedule) -> EVDay:
    """The EV trip of ``date`` (deterministic in ``date`` and ``schedule.base_seed``)."""
    rng = np.random.default_rng([schedule.base_seed, date.toordinal()])
    weekend = date.weekday() >= 5
    if weekend:
        has_trip = bool(rng.random() < schedule.weekend_trip_probability)
        dep_range, arr_range = schedule.weekend_departure_hours, schedule.weekend_arrival_hours
        mean, std = schedule.weekend_trip_kwh_mean, schedule.weekend_trip_kwh_std
    else:
        has_trip = True
        dep_range, arr_range = schedule.weekday_departure_hours, schedule.weekday_arrival_hours
        mean, std = schedule.weekday_trip_kwh_mean, schedule.weekday_trip_kwh_std
    # Always draw the same numbers so the random stream does not depend on has_trip.
    dep = int(rng.integers(dep_range[0], dep_range[1] + 1))
    arr = int(rng.integers(arr_range[0], arr_range[1] + 1))
    trip = float(np.clip(rng.normal(mean, std), *schedule.trip_kwh_clip))
    if not has_trip:
        return EVDay(date, None, None, 0.0)
    return EVDay(date, dep, arr, trip)
