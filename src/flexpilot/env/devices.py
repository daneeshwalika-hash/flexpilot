"""Physical models of battery, EV and heat pump."""

from __future__ import annotations

import math
from dataclasses import dataclass

from flexpilot import config
from flexpilot.env.safety import clip_battery_energy


@dataclass
class Battery:
    """Home battery (Heimspeicher) with symmetric one-way efficiency eta = sqrt(roundtrip).

    Energies are grid-side (AC) energies in kWh per step, positive = charge:
    charging E raises SoC by eta*E/C, discharging E lowers SoC by E/(eta*C).
    """

    capacity_kwh: float
    max_power_kw: float
    soc_min: float
    soc_max: float
    efficiency_roundtrip: float
    soc: float = 0.5

    @property
    def eta(self) -> float:
        """One-way efficiency per direction."""
        return math.sqrt(self.efficiency_roundtrip)

    @property
    def energy_kwh(self) -> float:
        """Stored energy SoC * capacity."""
        return self.soc * self.capacity_kwh

    @classmethod
    def from_config(cls, cfg: config.Battery, soc: float = 0.5) -> Battery:
        return cls(
            capacity_kwh=cfg.capacity_kwh,
            max_power_kw=cfg.max_power_kw,
            soc_min=cfg.soc_min,
            soc_max=cfg.soc_max,
            efficiency_roundtrip=cfg.efficiency_roundtrip,
            soc=soc,
        )

    def apply(self, energy_request_kwh: float, dt_h: float = 1.0) -> tuple[float, float, float]:
        """Charge (+) or discharge (-) for one step and update the SoC.

        The request is clipped to the feasible range first (normally the safety layer has
        already done this). Returns (actual_battery_energy_kwh, grid_side_energy_kwh, new_soc):
        the change of stored energy in the cell, the energy exchanged with the house bus and
        the new state of charge.
        """
        grid_side, _ = clip_battery_energy(energy_request_kwh, self, self.soc, dt_h)
        if grid_side >= 0:
            stored = self.eta * grid_side
        else:
            stored = grid_side / self.eta
        new_soc = self.soc + stored / self.capacity_kwh
        # Remove floating-point overshoot at the limits.
        self.soc = min(max(new_soc, self.soc_min), self.soc_max)
        return stored, grid_side, self.soc
