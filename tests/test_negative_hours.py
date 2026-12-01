"""Tests for the negative-price counting."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from flexpilot.analysis.negative_hours import hourly_negative_counts, load_raw_prices, quarter_hour_counts


def test_hourly_counts_per_local_year() -> None:
    ts = pd.date_range("2024-12-31 22:00", periods=4, freq="h", tz="UTC").tz_convert("Europe/Berlin")  # 23:00, 00:00 ...
    df = pd.DataFrame({"ts_local": ts.astype(str), "price_eur_kwh": [-0.1, -0.2, 0.0, 0.1]})
    out = hourly_negative_counts(df)
    assert out.loc[2024, "negative"] == 1 and out.loc[2025, "negative"] == 1 and out.loc[2025, "zero"] == 1


def test_quarter_hour_counts(tmp_path: Path) -> None:
    hour = [1_759_276_800 + 3600 * i for i in range(2)]  # hourly part (before 15-min), 2025-10-01 00:00 UTC onward is 15-min
    qh = [1_759_276_800 + 7200 + 900 * i for i in range(8)]  # two hours of quarter-hours
    prices = [5.0, 5.0] + [-1, 1, 1, 1] + [-4, -4, -4, 4]
    ts = hour + qh
    (tmp_path / "price_DE-LU_x.json").write_text(json.dumps({"unix_seconds": ts, "price": prices}))
    out = quarter_hour_counts(load_raw_prices(tmp_path))
    row = out.loc[2025]
    assert row["negative_quarter_hours"] == 4 and row["hours_with_negative_qh"] == 2 and row["hours_mean_negative"] == 1
