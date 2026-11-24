"""Tests for the day splits."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from flexpilot.data.splits import complete_days, load_hourly, split_days


def hourly(start: str, end: str) -> pd.DataFrame:
    """Synthetic hourly table between two local midnights (end exclusive)."""
    ts = pd.date_range(
        pd.Timestamp(start).tz_localize("Europe/Berlin"),
        pd.Timestamp(end).tz_localize("Europe/Berlin"),
        freq="h",
        inclusive="left",
    ).tz_convert("UTC")
    return pd.DataFrame({"ts_utc": ts, "ts_local": ts.tz_convert("Europe/Berlin"), "price_eur_kwh": 0.1})


def test_sample_is_14_train_days() -> None:
    df = load_hourly(sample=True)
    days = split_days(df, "train")
    assert len(days) == 14 and days[0] == dt.date(2024, 1, 1)
    assert split_days(df, "val") == [] and split_days(df, "test") == []


def test_dst_days_skipped() -> None:
    df = hourly("2025-10-24", "2025-10-29")  # autumn DST switch on 2025-10-26
    days = complete_days(df)
    assert dt.date(2025, 10, 26) not in days
    assert len(days) == 4


def test_split_boundaries() -> None:
    df = hourly("2025-09-29", "2026-01-03")
    assert split_days(df, "train")[-1] == dt.date(2025, 9, 30)
    val = split_days(df, "val")
    assert val[0] == dt.date(2025, 10, 1) and val[-1] == dt.date(2025, 12, 31)
    assert dt.date(2025, 10, 26) not in val
    assert split_days(df, "test") == [dt.date(2026, 1, 1), dt.date(2026, 1, 2)]
    with pytest.raises(ValueError):
        split_days(df, "holdout")  # type: ignore[arg-type]


def test_partial_day_skipped() -> None:
    df = hourly("2024-01-01", "2024-01-03").iloc[:-1]
    assert complete_days(df) == [dt.date(2024, 1, 1)]
