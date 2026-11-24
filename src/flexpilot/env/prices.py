"""End-customer buy and feed-in prices per hour.

Buy price = day-ahead price + markup (taxes, levies, margin) + §14a grid fee of the hour's
window (zeitvariables Netzentgelt). Feed-in price = fixed tariff (Einspeisevergütung), but 0 in
hours with a negative day-ahead price if the Solarspitzengesetz rule is enabled.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from flexpilot.config import HouseholdConfig

WINDOWS: tuple[str, ...] = ("low", "normal", "high")


def window_index(hours_local: npt.ArrayLike, cfg: HouseholdConfig) -> npt.NDArray[np.int64]:
    """Index into WINDOWS (0 low, 1 normal, 2 high) for each local hour of day."""
    lookup = np.full(24, -1, dtype=np.int64)
    for i, name in enumerate(WINDOWS):
        lookup[list(getattr(cfg.grid_fee, name).hours)] = i
    if (lookup < 0).any():
        raise ValueError(f"Hours without a §14a window: {np.flatnonzero(lookup < 0).tolist()}")
    return lookup[np.asarray(hours_local, dtype=np.int64) % 24]


def grid_fee(hours_local: npt.ArrayLike, cfg: HouseholdConfig) -> npt.NDArray[np.float64]:
    """§14a grid fee in EUR/kWh for each local hour of day."""
    fees = np.array([getattr(cfg.grid_fee, name).eur_per_kwh for name in WINDOWS])
    return fees[window_index(hours_local, cfg)]


def buy_price(
    day_ahead_eur_kwh: npt.ArrayLike, hours_local: npt.ArrayLike, cfg: HouseholdConfig
) -> npt.NDArray[np.float64]:
    """Final buy price in EUR/kWh per hour."""
    da = np.asarray(day_ahead_eur_kwh, dtype=np.float64)
    return da + cfg.price_markup_eur_per_kwh + grid_fee(hours_local, cfg)


def feed_in_price(day_ahead_eur_kwh: npt.ArrayLike, cfg: HouseholdConfig) -> npt.NDArray[np.float64]:
    """Feed-in price in EUR/kWh per hour (0 at negative day-ahead prices if the rule is on)."""
    da = np.asarray(day_ahead_eur_kwh, dtype=np.float64)
    price = np.full(da.shape, cfg.feed_in_eur_per_kwh)
    if cfg.no_feed_in_at_negative_price:
        price[da < 0] = 0.0
    return price
