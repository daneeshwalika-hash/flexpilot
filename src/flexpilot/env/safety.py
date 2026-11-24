"""Safety layer that clips agent actions to feasible limits."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flexpilot.env.devices import Battery

CLIP_TOLERANCE_KWH = 1e-9


def clip_battery_energy(request_kwh: float, battery: Battery, soc: float, dt_h: float = 1.0) -> tuple[float, bool]:
    """Clip a grid-side battery energy request (kWh, + = charge) to the feasible range.

    Limits: |energy| <= max_power_kw * dt_h, and the resulting SoC stays within
    [soc_min, soc_max] given the one-way efficiency eta. Returns (clipped_kwh, clipped).
    """
    eta = battery.eta
    max_by_power = battery.max_power_kw * dt_h
    # Charging E stores eta*E; discharging E removes E/eta from the cell.
    max_charge = max(0.0, (battery.soc_max - soc) * battery.capacity_kwh / eta)
    max_discharge = max(0.0, (soc - battery.soc_min) * battery.capacity_kwh * eta)
    upper = min(max_by_power, max_charge)
    lower = -min(max_by_power, max_discharge)
    value = min(max(request_kwh, lower), upper)
    return value, not math.isclose(value, request_kwh, abs_tol=CLIP_TOLERANCE_KWH)
