"""Split one hour of the household into directed energy flows (for plots, checks and the viewer)."""

from __future__ import annotations

FLOW_EPS_KWH = 1e-6
FLOW_KEYS: tuple[str, ...] = (
    "pv_house",
    "pv_battery",
    "pv_grid",
    "grid_house",
    "grid_battery",
    "battery_house",
    "battery_grid",
)


def energy_flows(pv: float, load: float, battery_grid_kwh: float) -> dict[str, float]:
    """Directed flows (kWh) between PV, house, battery and grid for one hour.

    PV serves the house first, then charges the battery, the rest is exported. A discharging
    battery serves the remaining house load first; anything left over would go to the grid
    (``battery_grid``, never > 0 for the env's modes). The grid flows sum to the env's
    import / export.
    """
    pv_house = min(pv, load)
    surplus = pv - pv_house
    residual = load - pv_house
    flows = dict.fromkeys(FLOW_KEYS, 0.0)
    flows["pv_house"] = pv_house
    if battery_grid_kwh >= 0:  # charging (or idle)
        flows["pv_battery"] = min(surplus, battery_grid_kwh)
        flows["grid_battery"] = battery_grid_kwh - flows["pv_battery"]
        flows["pv_grid"] = surplus - flows["pv_battery"]
        flows["grid_house"] = residual
    else:
        discharge = -battery_grid_kwh
        flows["battery_house"] = min(residual, discharge)
        flows["battery_grid"] = discharge - flows["battery_house"]
        flows["grid_house"] = residual - flows["battery_house"]
        flows["pv_grid"] = surplus
    return {k: (v if v > FLOW_EPS_KWH else 0.0) for k, v in flows.items()}
