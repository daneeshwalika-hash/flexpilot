"""Load the household YAML config into frozen, validated dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "household_default.yaml"


class ConfigError(ValueError):
    """Raised when the config file is missing fields or contains invalid values."""


@dataclass(frozen=True)
class Location:
    name: str
    lat: float
    lon: float


@dataclass(frozen=True)
class Battery:
    capacity_kwh: float
    max_power_kw: float
    soc_min: float
    soc_max: float
    efficiency_roundtrip: float


@dataclass(frozen=True)
class FeeWindow:
    eur_per_kwh: float
    hours: tuple[int, ...]


FEE_WINDOW_NAMES: tuple[str, ...] = ("low", "standard", "high")  # internal order (observation one-hot)
FEE_TIER_KEYS: dict[str, str] = {"low": "NT", "standard": "ST", "high": "HT"}  # config tier name of each window


def quarter_of_month(month: int) -> int:
    """Calendar quarter 1..4 of a month 1..12."""
    return (int(month) - 1) // 3 + 1


@dataclass(frozen=True)
class GridFee:
    """§14a Modul 3 grid fee: low (NT) / standard (ST) / high (HT) windows by local hour.

    The windows apply only in ``active_quarters``; in the other quarters every hour is standard.
    """

    low: FeeWindow
    standard: FeeWindow
    high: FeeWindow
    active_quarters: tuple[int, ...] = (1, 2, 3, 4)

    def window_for(self, hour: int, month: int) -> str:
        """Window name ("low", "standard", "high") of a local hour of day in a month 1..12."""
        if quarter_of_month(month) not in self.active_quarters:
            return "standard"
        for name in FEE_WINDOW_NAMES:
            if hour % 24 in getattr(self, name).hours:
                return name
        raise ConfigError(f"No grid fee window for hour {hour}")

    def fee_for_hour(self, hour: int, month: int) -> float:
        """Grid fee (EUR/kWh) that applies in the given local hour of day and month."""
        return float(getattr(self, self.window_for(hour, month)).eur_per_kwh)


@dataclass(frozen=True)
class OptionalDevice:
    enabled: bool = False


@dataclass(frozen=True)
class EVSchedule:
    """Random trips of the electric vehicle (generated per date, see ``flexpilot.env.ev_schedule``)."""

    base_seed: int = 2026
    weekday_departure_hours: tuple[int, int] = (6, 8)  # uniform integer, inclusive
    weekday_arrival_hours: tuple[int, int] = (17, 19)
    weekday_trip_kwh_mean: float = 7.2
    weekday_trip_kwh_std: float = 2.0
    weekend_trip_probability: float = 0.5
    weekend_departure_hours: tuple[int, int] = (10, 12)
    weekend_arrival_hours: tuple[int, int] = (15, 17)
    weekend_trip_kwh_mean: float = 10.0
    weekend_trip_kwh_std: float = 3.0
    trip_kwh_clip: tuple[float, float] = (3.0, 15.0)


@dataclass(frozen=True)
class EVConfig:
    """Electric vehicle (Layer B). ``enabled=False`` leaves the environment exactly as in Layer A."""

    enabled: bool = False
    capacity_kwh: float = 60.0
    max_power_kw: float = 11.0  # wallbox
    charging_efficiency: float = 0.90
    soc_min: float = 0.0
    soc_max: float = 1.0
    target_soc: float = 0.80  # required at every departure
    shortfall_price_eur_per_kwh: float = 0.79  # public fast-charging replacement cost
    # EV SoC at 00:00 = clip(target_soc - previous day's trip energy / capacity, clip) (target if no trip yesterday);
    # in training uniform noise of +-start_soc_noise is added before clipping.
    shield_margin_kwh: float = 0.5  # EVSafetyShield: safety margin on the energy still needed before the departure
    pv_plan_min_surplus_kw: float = 1.4  # EV_SmartPV: PV surplus (after house and battery) needed to charge from PV
    start_soc_noise: float = 0.10
    start_soc_clip: tuple[float, float] = (0.1, 1.0)
    schedule: EVSchedule = EVSchedule()


@dataclass(frozen=True)
class HouseholdConfig:
    location: Location
    pv_kwp: float
    pv_performance_ratio: float
    battery: Battery
    base_load_kwh_per_year: float
    feed_in_eur_per_kwh: float
    vat: float  # factor, e.g. 1.19
    levies: tuple[tuple[str, float], ...]  # (name, net EUR/kWh) components
    supplier_margin_eur_per_kwh: float
    grid_fee: GridFee
    ev: EVConfig
    heat_pump: OptionalDevice
    episode_hours: int
    gamma: float
    seed: int
    no_feed_in_at_negative_price: bool = True
    wear_cost_eur_per_kwh: float = 0.02
    forecast_noise: float = 0.10
    tariff_version: str = ""  # e.g. "netzebw_2026_v2"; every brain record carries it

    @property
    def levies_eur_per_kwh(self) -> float:
        """Sum of all net levies and taxes per kWh (Stromsteuer, Konzessionsabgabe, Umlagen)."""
        return float(sum(v for _, v in self.levies))


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    _require(isinstance(value, dict), f"Missing or invalid section '{key}'")
    return value


def _fee_window(tiers: dict[str, Any], name: str) -> FeeWindow:
    """One tier (``NT`` / ``ST`` / ``HT``) of ``grid_fee.tiers``: net price and [start, end) hour ranges."""
    key = FEE_TIER_KEYS[name]
    try:
        sec = tiers[key]
        hours: list[int] = []
        for start, end in sec["hours"]:
            _require(0 <= int(start) < int(end) <= 24, f"grid_fee.tiers.{key}: range [{start}, {end}) must be within 0..24")
            hours.extend(range(int(start), int(end)))
        return FeeWindow(float(sec["eur_per_kwh"]), tuple(hours))
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid grid_fee.tiers.{key}: {exc!r}") from exc


def _validate(cfg: HouseholdConfig) -> None:
    b = cfg.battery
    _require(0.0 <= b.soc_min < b.soc_max <= 1.0, "battery: need 0 <= soc_min < soc_max <= 1")
    _require(b.capacity_kwh > 0 and b.max_power_kw > 0, "battery: capacity and power must be > 0")
    _require(0.0 < b.efficiency_roundtrip <= 1.0, "battery: efficiency_roundtrip must be in (0, 1]")
    _require(cfg.pv_kwp >= 0, "pv_kwp must be >= 0")
    _require(0.0 < cfg.pv_performance_ratio <= 1.0, "pv_performance_ratio must be in (0, 1]")
    _require(cfg.base_load_kwh_per_year > 0, "base_load_kwh_per_year must be > 0")
    _require(-90 <= cfg.location.lat <= 90 and -180 <= cfg.location.lon <= 180, "invalid location")
    _require(cfg.episode_hours > 0, "episode_hours must be > 0")
    _require(0.0 < cfg.gamma <= 1.0, "gamma must be in (0, 1]")
    _require(cfg.wear_cost_eur_per_kwh >= 0, "wear_cost_eur_per_kwh must be >= 0")
    _require(0.0 <= cfg.forecast_noise < 1.0, "forecast_noise must be in [0, 1)")
    _require(1.0 <= cfg.vat < 2.0, "vat must be a factor in [1, 2), e.g. 1.19")
    _require(len(cfg.levies) > 0 and all(v >= 0 for _, v in cfg.levies), "levies_eur_per_kwh: need >= 0 components")
    _require(cfg.supplier_margin_eur_per_kwh >= 0, "supplier_margin_eur_per_kwh must be >= 0")
    hours = sorted(h for w in (cfg.grid_fee.low, cfg.grid_fee.standard, cfg.grid_fee.high) for h in w.hours)
    _require(hours == list(range(24)), "grid_fee windows must cover each hour 0-23 exactly once")
    q = cfg.grid_fee.active_quarters
    ev = cfg.ev
    _require(ev.capacity_kwh > 0 and ev.max_power_kw > 0, "ev: capacity and power must be > 0")
    _require(0.0 < ev.charging_efficiency <= 1.0, "ev: charging_efficiency must be in (0, 1]")
    _require(0.0 <= ev.soc_min < ev.soc_max <= 1.0, "ev: need 0 <= soc_min < soc_max <= 1")
    _require(ev.soc_min <= ev.target_soc <= ev.soc_max, "ev: target_soc must lie within the SoC limits")
    _require(ev.shortfall_price_eur_per_kwh >= 0, "ev: shortfall price must be >= 0")
    _require(ev.start_soc_noise >= 0, "ev: start_soc_noise must be >= 0")
    _require(0.0 <= ev.start_soc_clip[0] <= ev.start_soc_clip[1] <= 1.0, "ev: invalid start_soc_clip")
    for lo, hi in (ev.schedule.weekday_departure_hours, ev.schedule.weekday_arrival_hours,
                   ev.schedule.weekend_departure_hours, ev.schedule.weekend_arrival_hours):  # fmt: skip
        _require(0 <= lo <= hi <= 23, "ev.schedule: hour ranges must be within 0..23")
    _require(
        ev.schedule.weekday_departure_hours[1] < ev.schedule.weekday_arrival_hours[0]
        and ev.schedule.weekend_departure_hours[1] < ev.schedule.weekend_arrival_hours[0],
        "ev.schedule: a trip must end after it starts (latest departure < earliest arrival)",
    )
    _require(
        len(set(q)) == len(q) and set(q) <= {1, 2, 3, 4}, "grid_fee.active_quarters must be distinct values in 1..4"
    )


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read_yaml(path: Path) -> Any:
    """YAML mapping; a ``base: other.yaml`` key (relative path) is loaded first and deep-merged under this file."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if isinstance(raw, dict) and "base" in raw:
        raw = dict(raw)
        base = _read_yaml(path.parent / str(raw.pop("base")))
        raw = _deep_merge(base, raw)
    return raw


def _ev_config(raw: dict[str, Any]) -> EVConfig:
    sched = {k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.get("schedule", {}).items()}
    flat = {k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.items() if k != "schedule"}
    return EVConfig(**flat, schedule=EVSchedule(**sched))


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> HouseholdConfig:
    """Load and validate a household config from a YAML file (optionally with ``base:`` inheritance)."""
    raw = _read_yaml(Path(path))
    _require(isinstance(raw, dict), "Config root must be a mapping")
    try:
        loc = _section(raw, "location")
        fee = _section(raw, "grid_fee")
        tiers = _section(fee, "tiers")
        _require(bool(raw.get("tariff_version")), "Missing 'tariff_version' (e.g. netzebw_2026_v2)")
        cfg = HouseholdConfig(
            location=Location(str(loc["name"]), float(loc["lat"]), float(loc["lon"])),
            pv_kwp=float(raw["pv_kwp"]),
            pv_performance_ratio=float(raw["pv_performance_ratio"]),
            battery=Battery(**{k: float(v) for k, v in _section(raw, "battery").items()}),
            base_load_kwh_per_year=float(raw["base_load_kwh_per_year"]),
            feed_in_eur_per_kwh=float(raw["feed_in_eur_per_kwh"]),
            vat=float(raw["vat"]),
            levies=tuple((str(k), float(v)) for k, v in _section(raw, "levies_eur_per_kwh").items()),
            supplier_margin_eur_per_kwh=float(raw["supplier_margin_eur_per_kwh"]),
            grid_fee=GridFee(
                low=_fee_window(tiers, "low"),
                standard=_fee_window(tiers, "standard"),
                high=_fee_window(tiers, "high"),
                active_quarters=tuple(int(q) for q in fee.get("active_quarters", [1, 2, 3, 4])),
            ),
            ev=_ev_config(_section(raw, "ev")),
            heat_pump=OptionalDevice(bool(_section(raw, "heat_pump").get("enabled", False))),
            episode_hours=int(raw["episode_hours"]),
            gamma=float(raw["gamma"]),
            seed=int(raw["seed"]),
            no_feed_in_at_negative_price=bool(raw.get("no_feed_in_at_negative_price", True)),
            wear_cost_eur_per_kwh=float(raw.get("wear_cost_eur_per_kwh", 0.02)),
            forecast_noise=float(raw.get("forecast_noise", 0.10)),
            tariff_version=str(raw["tariff_version"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(f"Invalid config: {exc!r}") from exc
    _validate(cfg)
    return cfg
