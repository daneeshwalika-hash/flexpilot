"""End-customer buy and feed-in prices per hour.

Buy price (gross) = VAT x (day-ahead price + levies (Stromsteuer, Konzessionsabgabe, Umlagen) +
supplier margin + §14a grid fee of the hour's window (zeitvariables Netzentgelt, Modul 3)). The windows (low NT / standard ST /
high HT) depend on the local hour and, because Modul 3 is only active in some quarters, on the
local month: outside ``grid_fee.active_quarters`` every hour is standard. Feed-in price = fixed
tariff (Einspeisevergütung, no VAT for small PV, §12(3) UStG), but 0 in hours with a negative day-ahead price if the
Solarspitzengesetz rule (§51 EEG) is enabled.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from flexpilot.config import FEE_WINDOW_NAMES, HouseholdConfig

WINDOWS: tuple[str, ...] = FEE_WINDOW_NAMES  # ("low", "standard", "high")
STANDARD = WINDOWS.index("standard")


def window_index(
    hours_local: npt.ArrayLike, months_local: npt.ArrayLike, cfg: HouseholdConfig
) -> npt.NDArray[np.int64]:
    """Index into WINDOWS (0 low, 1 standard, 2 high) per local hour of day and month 1..12."""
    lookup = np.full(24, -1, dtype=np.int64)
    for i, name in enumerate(WINDOWS):
        lookup[list(getattr(cfg.grid_fee, name).hours)] = i
    if (lookup < 0).any():
        raise ValueError(f"Hours without a §14a window: {np.flatnonzero(lookup < 0).tolist()}")
    hours = np.asarray(hours_local, dtype=np.int64) % 24
    months = np.broadcast_to(np.asarray(months_local, dtype=np.int64), hours.shape)
    if ((months < 1) | (months > 12)).any():
        raise ValueError("months must be in 1..12")
    active = np.isin((months - 1) // 3 + 1, list(cfg.grid_fee.active_quarters))
    return np.where(active, lookup[hours], STANDARD)


def grid_fee(hours_local: npt.ArrayLike, months_local: npt.ArrayLike, cfg: HouseholdConfig) -> npt.NDArray[np.float64]:
    """§14a grid fee in EUR/kWh per local hour of day and month."""
    fees = np.array([getattr(cfg.grid_fee, name).eur_per_kwh for name in WINDOWS])
    return fees[window_index(hours_local, months_local, cfg)]


def buy_price(
    day_ahead_eur_kwh: npt.ArrayLike, hours_local: npt.ArrayLike, months_local: npt.ArrayLike, cfg: HouseholdConfig
) -> npt.NDArray[np.float64]:
    """Gross household buy price in EUR/kWh per hour.

    buy = vat * (day_ahead + levies + supplier_margin + §14a grid fee). VAT applies to the whole
    net price, also when the day-ahead price is negative.
    """
    da = np.asarray(day_ahead_eur_kwh, dtype=np.float64)
    net = da + cfg.levies_eur_per_kwh + cfg.supplier_margin_eur_per_kwh + grid_fee(hours_local, months_local, cfg)
    return cfg.vat * net


def feed_in_price(day_ahead_eur_kwh: npt.ArrayLike, cfg: HouseholdConfig) -> npt.NDArray[np.float64]:
    """Feed-in price in EUR/kWh per hour (0 at negative day-ahead prices if the rule is on)."""
    da = np.asarray(day_ahead_eur_kwh, dtype=np.float64)
    price = np.full(da.shape, cfg.feed_in_eur_per_kwh)
    if cfg.no_feed_in_at_negative_price:
        price[da < 0] = 0.0
    return price
