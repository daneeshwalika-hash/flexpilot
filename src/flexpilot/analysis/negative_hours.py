"""Count negative day-ahead prices per year (hours, and quarter-hours since the 15-min day-ahead market, 01.10.2025)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def hourly_negative_counts(hourly: pd.DataFrame) -> pd.DataFrame:
    """Per local year: hours in the file, hours with price < 0, hours with price == 0 (column ``price_eur_kwh``, ``ts_local``)."""
    year = pd.to_datetime(hourly["ts_local"], utc=True).dt.tz_convert("Europe/Berlin").dt.year
    p = hourly["price_eur_kwh"]
    return pd.DataFrame({"hours": p.groupby(year).size(), "negative": (p < 0).groupby(year).sum(), "zero": (p == 0).groupby(year).sum()})


def load_raw_prices(folder: Path) -> pd.DataFrame:
    """All Energy-Charts price JSON files as one frame (utc, price EUR/MWh, native step in s), duplicates removed."""
    frames = []
    for f in sorted(folder.glob("price_DE-LU_*.json")):
        d = json.loads(f.read_text())
        frames.append(pd.DataFrame({"t": d["unix_seconds"], "price": d["price"]}))
    raw = pd.concat(frames).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    raw["utc"] = pd.to_datetime(raw["t"], unit="s", utc=True)
    raw["step_s"] = raw["t"].diff().fillna(3600).astype(int)
    return raw


def quarter_hour_counts(raw: pd.DataFrame) -> pd.DataFrame:
    """Per local year, for the 15-min part of ``raw``: quarter-hours, negative quarter-hours, hours with >= 1 negative
    quarter-hour and hours whose quarter-hour mean is < 0 (what the hourly file contains)."""
    first = raw.loc[raw["step_s"] == 900, "t"].min()
    q = raw[raw["t"] >= first - 900].copy()  # include the 00:00 quarter-hour that precedes the first 900 s step
    q["hour"] = q["utc"].dt.floor("h")
    q["year"] = q["utc"].dt.tz_convert("Europe/Berlin").dt.year
    q["neg"] = q["price"] < 0
    per_hour = q.groupby(["year", "hour"]).agg(neg=("neg", "any"), mean=("price", "mean")).reset_index()
    return pd.DataFrame({
        "quarter_hours": q.groupby("year").size(),
        "negative_quarter_hours": q.groupby("year")["neg"].sum(),
        "hours_with_negative_qh": per_hour.groupby("year")["neg"].sum(),
        "hours_mean_negative": (per_hour["mean"] < 0).groupby(per_hour["year"]).sum(),
    })  # fmt: skip
