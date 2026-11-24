"""Loaders for day-ahead prices, weather/PV and household base load.

All public input data for FlexPilot is downloaded here, cached as raw API responses in
``data/raw/`` and combined into one clean hourly table (``data/processed/``).

Conventions
-----------
* Every timestamp marks the START of its hour (interval-beginning convention).
* ``ts_utc`` is the canonical key (tz-aware UTC); ``ts_local`` is the same instant in
  Europe/Berlin (Mitteleuropäische Zeit / Sommerzeit), so a local day has 23 hours on the
  spring DST switch (Zeitumstellung) and 25 hours in autumn.
* Prices are in EUR/kWh, PV power and load in kW (hourly average = kWh per hour).

Sources
-------
* Day-ahead prices DE-LU (Day-Ahead-Börsenstrompreis): Energy-Charts API (Fraunhofer ISE),
  fallback SMARD (Bundesnetzagentur). Since 2025-10-01 the market has 15-minute products
  (Viertelstundenprodukte); all prices are resampled to the hourly mean.
* Weather: Open-Meteo historical archive (temperature, global horizontal and tilted irradiance).
* Base load: BDEW H0 standard load profile (Standardlastprofil Haushalt) via ``demandlib``.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from flexpilot.config import HouseholdConfig

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "hourly_2024_2026.parquet"
SAMPLE_PATH = PROJECT_ROOT / "data" / "sample" / "hourly_sample.parquet"

LOCAL_TZ = "Europe/Berlin"
COLUMNS = ["ts_utc", "ts_local", "price_eur_kwh", "temp_c", "pv_kw", "load_kw"]

ENERGY_CHARTS_URL = "https://api.energy-charts.info/price"
SMARD_BASE_URL = "https://www.smard.de/app/chart_data"
SMARD_FILTER_PRICE_DE_LU = 4169  # SMARD filter id: "Marktpreis Deutschland/Luxemburg"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

PV_TILT_DEG = 35
PV_AZIMUTH_DEG = 0  # Open-Meteo convention: 0 = south
# The Open-Meteo archive also returns very recent hours (filled from forecast models);
# keep this many days of distance from today so only (re)analysis data is used.
WEATHER_LAG_DAYS = 4

REQUEST_TIMEOUT_S = 60
REQUEST_RETRIES = 3


# --------------------------------------------------------------------------------------
# HTTP helpers and raw cache
# --------------------------------------------------------------------------------------
def make_session() -> requests.Session:
    """Return a requests session with 3 retries and exponential backoff."""
    retry = Retry(
        total=REQUEST_RETRIES,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "flexpilot-data-loader/0.1"
    return session


def cached_get_json(
    session: requests.Session,
    url: str,
    cache_path: Path,
    params: dict[str, Any] | None = None,
    force: bool = False,
) -> Any:
    """GET a JSON document, caching the raw response at ``cache_path``.

    If the cache file exists and ``force`` is False, no request is made.
    """
    if cache_path.exists() and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    resp = session.get(url, params=params, timeout=REQUEST_TIMEOUT_S)
    resp.raise_for_status()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(resp.text, encoding="utf-8")
    return resp.json()


# --------------------------------------------------------------------------------------
# Time helpers
# --------------------------------------------------------------------------------------
def month_windows(start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> Iterator[tuple[pd.Timestamp, pd.Timestamp]]:
    """Yield [start, end) windows that follow local calendar months and cover [start_utc, end_utc)."""
    cur = start_utc
    while cur < end_utc:
        local = cur.tz_convert(LOCAL_TZ)
        next_month = (local.replace(day=1, hour=0, minute=0, second=0) + pd.offsets.MonthBegin(1)).tz_convert("UTC")
        nxt = min(next_month, end_utc)
        yield cur, nxt
        cur = nxt


def local_day_hours(day: dt.date) -> int:
    """Number of hours of a local Europe/Berlin day: 23 on spring DST day, 25 in autumn, else 24."""
    start = pd.Timestamp(day).tz_localize(LOCAL_TZ)
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ)
    return int((end - start) / pd.Timedelta(hours=1))


def check_hourly_index(index: pd.DatetimeIndex) -> dict[str, list[pd.Timestamp]]:
    """Check a UTC index for duplicated and missing hours between its first and last value."""
    duplicated = list(index[index.duplicated()])
    if len(index) == 0:
        return {"duplicated": duplicated, "missing": []}
    full = pd.date_range(index.min(), index.max(), freq="h")
    missing = list(full.difference(index))
    return {"duplicated": duplicated, "missing": missing}


def summarize_gaps(missing: list[pd.Timestamp]) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Group missing hours into contiguous (first, last, n_hours) gaps."""
    gaps: list[tuple[pd.Timestamp, pd.Timestamp, int]] = []
    for ts in sorted(missing):
        if gaps and ts - gaps[-1][1] == pd.Timedelta(hours=1):
            first, _, n = gaps[-1]
            gaps[-1] = (first, ts, n + 1)
        else:
            gaps.append((ts, ts, 1))
    return gaps


# --------------------------------------------------------------------------------------
# Day-ahead prices
# --------------------------------------------------------------------------------------
@dataclass
class PriceReport:
    """What happened while loading prices (resolutions seen, fallbacks, incomplete hours)."""

    resolutions_min: dict[int, int] = field(default_factory=dict)  # resolution -> number of samples
    fallback_months: list[str] = field(default_factory=list)
    incomplete_hours: list[pd.Timestamp] = field(default_factory=list)


def fetch_prices_energy_charts(
    session: requests.Session,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
) -> pd.Series:
    """Fetch DE-LU day-ahead prices (EUR/MWh, native resolution) from Energy-Charts for [start, end)."""
    fmt = "%Y-%m-%dT%H:%MZ"
    name = f"price_DE-LU_{start_utc.strftime('%Y%m%dT%H')}_{end_utc.strftime('%Y%m%dT%H')}.json"
    data = cached_get_json(
        session,
        ENERGY_CHARTS_URL,
        raw_dir / "energy_charts" / name,
        params={"bzn": "DE-LU", "start": start_utc.strftime(fmt), "end": end_utc.strftime(fmt)},
        force=force,
    )
    unit = str(data.get("unit", ""))
    if "MWh" not in unit:
        raise ValueError(f"Unexpected Energy-Charts price unit: {unit!r}")
    ts = pd.to_datetime(np.asarray(data["unix_seconds"], dtype="int64"), unit="s", utc=True)
    series = pd.Series(pd.to_numeric(pd.Series(data["price"]), errors="coerce").to_numpy(), index=ts, name="price")
    series = series.dropna()
    if series.empty:
        raise ValueError(f"Energy-Charts returned no prices for {start_utc} .. {end_utc}")
    return series[(series.index >= start_utc) & (series.index < end_utc)]


def fetch_prices_smard(
    session: requests.Session,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
) -> pd.Series:
    """Fetch hourly DE-LU day-ahead prices (EUR/MWh) from SMARD chart_data for [start, end).

    SMARD serves weekly chunks; the chunk index lists the chunk start times in ms.
    """
    base = f"{SMARD_BASE_URL}/{SMARD_FILTER_PRICE_DE_LU}/DE"
    # The index changes every week, so it is always fetched fresh (it is small).
    index = cached_get_json(session, f"{base}/index_hour.json", raw_dir / "smard" / "index_hour.json", force=True)
    starts = sorted(int(t) for t in index["timestamps"])
    start_ms, end_ms = int(start_utc.timestamp() * 1000), int(end_utc.timestamp() * 1000)
    week_ms = 7 * 24 * 3600 * 1000
    chunks = [t for t in starts if t < end_ms and t + week_ms + 3600 * 1000 > start_ms]
    parts: list[pd.Series] = []
    for t in chunks:
        name = f"{SMARD_FILTER_PRICE_DE_LU}_DE_hour_{t}.json"
        data = cached_get_json(session, f"{base}/{name}", raw_dir / "smard" / name, force=force)
        arr = [(ms, v) for ms, v in data["series"] if v is not None]
        if arr:
            ms, vals = zip(*arr, strict=True)
            parts.append(pd.Series(vals, index=pd.to_datetime(list(ms), unit="ms", utc=True), dtype="float64"))
    if not parts:
        raise ValueError(f"SMARD returned no prices for {start_utc} .. {end_utc}")
    series = pd.concat(parts).sort_index()
    series = series[~series.index.duplicated(keep="first")]
    return series[(series.index >= start_utc) & (series.index < end_utc)].rename("price")


def resample_prices_hourly(series: pd.Series, report: PriceReport | None = None) -> pd.Series:
    """Resample a native-resolution price series (EUR/MWh) to the hourly mean in EUR/kWh.

    The resolution is detected from the spacing of consecutive timestamps; data can switch
    from 60-minute to 15-minute products within one series (as on 2025-10-01).
    """
    series = series.sort_index()
    series = series[~series.index.duplicated(keep="first")]
    hour = series.index.floor("h")
    # Step to the next sample; the last sample of each hour inherits the step before it.
    step = pd.Series(series.index, index=series.index).diff().shift(-1)
    step = step.fillna(step.ffill().iloc[-1] if step.notna().any() else pd.Timedelta(hours=1))
    res_min = (step.dt.total_seconds() // 60).astype(int).clip(lower=1, upper=60)
    if report is not None:
        for r, n in res_min.value_counts().items():
            report.resolutions_min[int(r)] = report.resolutions_min.get(int(r), 0) + int(n)
    grouped = series.groupby(hour)
    hourly = grouped.mean()
    # Expected samples per hour = 60 / resolution (1 for hourly, 4 for 15-min products).
    expected = (60 // res_min).groupby(hour).max()
    incomplete = hourly.index[grouped.count() < expected]
    if report is not None and len(incomplete):
        report.incomplete_hours.extend(incomplete)
    hourly = hourly / 1000.0  # EUR/MWh -> EUR/kWh
    hourly.index.name = "ts_utc"
    return hourly.rename("price_eur_kwh")


def load_prices(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
    session: requests.Session | None = None,
) -> tuple[pd.Series, PriceReport]:
    """Load hourly DE-LU day-ahead prices in EUR/kWh, month by month, Energy-Charts first, SMARD as fallback."""
    session = session or make_session()
    report = PriceReport()
    hourly_parts: list[pd.Series] = []
    for w_start, w_end in month_windows(start_utc, end_utc):
        try:
            native = fetch_prices_energy_charts(session, w_start, w_end, raw_dir, force)
        except (requests.RequestException, ValueError, KeyError) as exc:
            label = w_start.tz_convert(LOCAL_TZ).strftime("%Y-%m")
            logger.warning("Energy-Charts failed for %s (%s); falling back to SMARD", label, exc)
            report.fallback_months.append(label)
            native = fetch_prices_smard(session, w_start, w_end, raw_dir, force)
        hourly_parts.append(resample_prices_hourly(native, report))
    hourly = pd.concat(hourly_parts).sort_index()
    hourly = hourly[~hourly.index.duplicated(keep="first")]
    return hourly, report


# --------------------------------------------------------------------------------------
# Weather and PV
# --------------------------------------------------------------------------------------
def load_weather(
    lat: float,
    lon: float,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Load hourly weather from the Open-Meteo archive, one request per calendar year.

    Returns columns temp_c, ghi_w_m2 (shortwave_radiation) and gti_w_m2 (global tilted
    irradiance, tilt 35°, south), indexed by UTC hour start. Open-Meteo radiation values are
    the mean of the PRECEDING hour, so they are shifted back by one hour to match the
    interval-start convention; temperature is an instantaneous value and is not shifted.
    """
    session = session or make_session()
    # One extra day on each side so the shift and the UTC/local offset never cut data.
    first_day = (start_utc - pd.Timedelta(days=1)).date()
    last_day = (end_utc + pd.Timedelta(days=1)).date()
    frames: list[pd.DataFrame] = []
    for year in range(first_day.year, last_day.year + 1):
        d0 = max(first_day, dt.date(year, 1, 1))
        d1 = min(last_day, dt.date(year, 12, 31))
        name = f"weather_{lat:.2f}_{lon:.2f}_{d0.isoformat()}_{d1.isoformat()}.json"
        data = cached_get_json(
            session,
            OPEN_METEO_ARCHIVE_URL,
            raw_dir / "open_meteo" / name,
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": d0.isoformat(),
                "end_date": d1.isoformat(),
                "hourly": "temperature_2m,shortwave_radiation,global_tilted_irradiance",
                "tilt": PV_TILT_DEG,
                "azimuth": PV_AZIMUTH_DEG,
                "timezone": "GMT",
            },
            force=force,
        )
        h = data["hourly"]
        idx = pd.to_datetime(pd.Series(h["time"]), utc=True)
        frames.append(
            pd.DataFrame(
                {
                    "temp_c": pd.to_numeric(pd.Series(h["temperature_2m"]), errors="coerce").to_numpy(),
                    "ghi_w_m2": pd.to_numeric(pd.Series(h["shortwave_radiation"]), errors="coerce").to_numpy(),
                    "gti_w_m2": pd.to_numeric(pd.Series(h["global_tilted_irradiance"]), errors="coerce").to_numpy(),
                },
                index=pd.DatetimeIndex(idx),
            )
        )
    weather = pd.concat(frames).sort_index()
    weather = weather[~weather.index.duplicated(keep="first")]
    radiation = weather[["ghi_w_m2", "gti_w_m2"]].copy()
    radiation.index = radiation.index - pd.Timedelta(hours=1)  # preceding-hour mean -> interval start
    out = weather[["temp_c"]].join(radiation, how="inner").dropna()
    out.index.name = "ts_utc"
    return out[(out.index >= start_utc) & (out.index < end_utc)]


def pv_power_kw(gti_w_m2: pd.Series, pv_kwp: float, performance_ratio: float) -> pd.Series:
    """PV AC power in kW: kWp * GTI / 1000 W/m² * performance ratio, never negative."""
    return (pv_kwp * gti_w_m2.clip(lower=0.0) / 1000.0 * performance_ratio).rename("pv_kw")


# --------------------------------------------------------------------------------------
# Household base load (BDEW H0)
# --------------------------------------------------------------------------------------
def easter_sunday(year: int) -> dt.date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ll = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ll) // 451
    month, day = divmod(h + ll - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


def bw_holidays(year: int) -> list[dt.date]:
    """Public holidays (gesetzliche Feiertage) in Baden-Württemberg for the given year."""
    easter = easter_sunday(year)
    fixed = [(1, 1), (1, 6), (5, 1), (10, 3), (11, 1), (12, 25), (12, 26)]
    moving = [-2, 1, 39, 50, 60]  # Good Friday, Easter Monday, Ascension, Whit Monday, Corpus Christi
    days = [dt.date(year, m, d) for m, d in fixed] + [easter + dt.timedelta(days=o) for o in moving]
    return sorted(days)


def _h0_profile_quarter_hours(year: int) -> pd.Series:
    """Dynamic BDEW H0 profile for one year in 15-minute steps, naive local wall-clock time.

    demandlib 0.2.2 calls ``warnings.simplefilter("error")`` internally, which turns pandas
    deprecation warnings into exceptions and leaks into the global warning state. The call is
    therefore wrapped so that this filter change is ignored and the global state is restored.
    """
    from demandlib import bdew

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mock.patch.object(warnings, "simplefilter", lambda *args, **kwargs: None):
            slp = bdew.ElecSlp(year, holidays=bw_holidays(year))
            profile = slp.get_profile({"h0_dyn": 1.0})["h0_dyn"]
    return profile.astype("float64")


def build_load_profile(year: int, annual_kwh: float) -> pd.Series:
    """Hourly household base load in kW for one local calendar year, indexed by UTC hour start.

    The H0 profile is defined on local wall-clock time without DST. It is mapped onto the real
    local hours: the skipped hour in spring is dropped, the repeated hour in autumn appears
    twice. The result is rescaled so that the year sums to ``annual_kwh``.
    """
    quarter = _h0_profile_quarter_hours(year)
    hourly_naive = quarter.groupby(quarter.index.floor("h")).mean()
    local_hours = pd.date_range(
        pd.Timestamp(year, 1, 1).tz_localize(LOCAL_TZ),
        pd.Timestamp(year + 1, 1, 1).tz_localize(LOCAL_TZ),
        freq="h",
        inclusive="left",
    )
    values = hourly_naive.reindex(local_hours.tz_localize(None)).to_numpy()
    if np.isnan(values).any():
        raise ValueError(f"H0 profile for {year} does not cover all local hours")
    load = pd.Series(values, index=local_hours.tz_convert("UTC"), name="load_kw")
    load = load * (annual_kwh / load.sum())  # 1-hour steps: sum of kW == kWh
    load.index.name = "ts_utc"
    return load


def load_base_load(start_utc: pd.Timestamp, end_utc: pd.Timestamp, annual_kwh: float) -> pd.Series:
    """Household base load in kW for [start, end); every full local year sums to ``annual_kwh``."""
    y0 = start_utc.tz_convert(LOCAL_TZ).year
    y1 = (end_utc - pd.Timedelta(hours=1)).tz_convert(LOCAL_TZ).year
    load = pd.concat([build_load_profile(y, annual_kwh) for y in range(y0, y1 + 1)])
    return load[(load.index >= start_utc) & (load.index < end_utc)]


# --------------------------------------------------------------------------------------
# Combined hourly table
# --------------------------------------------------------------------------------------
@dataclass
class BuildReport:
    """Diagnostics collected while building the hourly table."""

    prices: PriceReport
    source_rows: dict[str, int]
    duplicated: list[pd.Timestamp]
    gaps: list[tuple[pd.Timestamp, pd.Timestamp, int]]


def default_period(today: dt.date | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Default [start, end) in UTC: 2024-01-01 local midnight until the end of today - WEATHER_LAG_DAYS."""
    today = today or dt.date.today()
    last_day = today - dt.timedelta(days=WEATHER_LAG_DAYS)
    start = pd.Timestamp(2024, 1, 1).tz_localize(LOCAL_TZ).tz_convert("UTC")
    end = (pd.Timestamp(last_day) + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ).tz_convert("UTC")
    return start, end


def trim_to_full_local_days(df: pd.DataFrame) -> pd.DataFrame:
    """Drop a leading/trailing local day that is not complete (keeps DST days with 23/25 h)."""
    local_day = df["ts_local"].dt.tz_localize(None).dt.normalize()
    counts = local_day.value_counts()
    days = sorted(counts.index)
    keep = pd.Series(True, index=df.index)
    for day in (days[0], days[-1]):
        if counts[day] < local_day_hours(pd.Timestamp(day).date()):
            keep &= local_day != day
    return df[keep].reset_index(drop=True)


def build_hourly_table(
    cfg: HouseholdConfig,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
) -> tuple[pd.DataFrame, BuildReport]:
    """Download (or read cached) sources and inner-join them on ts_utc into one hourly table."""
    session = make_session()
    prices, price_report = load_prices(start_utc, end_utc, raw_dir, force, session)
    weather = load_weather(cfg.location.lat, cfg.location.lon, start_utc, end_utc, raw_dir, force, session)
    pv = pv_power_kw(weather["gti_w_m2"], cfg.pv_kwp, cfg.pv_performance_ratio)
    load = load_base_load(start_utc, end_utc, cfg.base_load_kwh_per_year)

    joined = (
        prices.to_frame()
        .join(weather[["temp_c"]], how="inner")
        .join(pv, how="inner")
        .join(load, how="inner")
        .sort_index()
    )
    df = joined.reset_index()
    df["ts_utc"] = df["ts_utc"].dt.tz_convert("UTC")
    df["ts_local"] = df["ts_utc"].dt.tz_convert(LOCAL_TZ)
    df = df[COLUMNS].astype({c: "float64" for c in COLUMNS[2:]})
    df = trim_to_full_local_days(df)

    check = check_hourly_index(pd.DatetimeIndex(df["ts_utc"]))
    report = BuildReport(
        prices=price_report,
        source_rows={"prices": len(prices), "weather": len(weather), "load": len(load), "joined": len(df)},
        duplicated=check["duplicated"],
        gaps=summarize_gaps(check["missing"]),
    )
    return df, report


def make_sample(df: pd.DataFrame, days: int = 14) -> pd.DataFrame:
    """First ``days`` local days of the table (default: 1-14 January 2024)."""
    first = df["ts_local"].iloc[0].normalize()
    return df[df["ts_local"] < first + pd.Timedelta(days=days)].reset_index(drop=True)


def annual_summary(df: pd.DataFrame, pv_kwp: float) -> pd.DataFrame:
    """Per local calendar year: rows, price stats, negative hours, PV yield and total load."""
    year = df["ts_local"].dt.year.rename("year")
    g = df.groupby(year)
    summary = pd.DataFrame(
        {
            "rows": g.size(),
            "price_min": g["price_eur_kwh"].min(),
            "price_mean": g["price_eur_kwh"].mean(),
            "price_max": g["price_eur_kwh"].max(),
            "neg_price_h": g["price_eur_kwh"].apply(lambda s: int((s < 0).sum())),
            "pv_kwh_per_kwp": g["pv_kw"].sum() / pv_kwp if pv_kwp > 0 else np.nan,
            "load_kwh": g["load_kw"].sum(),
        }
    )
    hours_in_year = pd.Series({y: (pd.Timestamp(y + 1, 1, 1) - pd.Timestamp(y, 1, 1)).days * 24 for y in summary.index})
    summary["complete"] = summary["rows"] >= hours_in_year
    return summary
