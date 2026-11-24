"""Tests for the data loaders. No network: only the committed sample and in-memory inputs."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest

from flexpilot.data.loaders import (
    COLUMNS,
    LOCAL_TZ,
    PROCESSED_PATH,
    SAMPLE_PATH,
    PriceReport,
    build_load_profile,
    bw_holidays,
    check_hourly_index,
    easter_sunday,
    local_day_hours,
    pv_power_kw,
    resample_prices_hourly,
    summarize_gaps,
)


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return pd.read_parquet(SAMPLE_PATH)


def hours_per_local_day(df: pd.DataFrame) -> pd.Series:
    return df.groupby(df["ts_local"].dt.date).size()


# ---- committed sample ----------------------------------------------------------------
def test_sample_columns_and_dtypes(sample: pd.DataFrame) -> None:
    assert list(sample.columns) == COLUMNS
    assert isinstance(sample["ts_utc"].dtype, pd.DatetimeTZDtype)
    assert str(sample["ts_utc"].dt.tz) == "UTC"
    assert isinstance(sample["ts_local"].dtype, pd.DatetimeTZDtype)
    assert str(sample["ts_local"].dt.tz) == LOCAL_TZ
    for col in ["price_eur_kwh", "temp_c", "pv_kw", "load_kw"]:
        assert sample[col].dtype == np.float64
    assert not sample.isna().any().any()


def test_sample_covers_first_14_days_of_2024(sample: pd.DataFrame) -> None:
    assert sample["ts_local"].iloc[0] == pd.Timestamp("2024-01-01 00:00", tz=LOCAL_TZ)
    assert sample["ts_local"].iloc[-1] == pd.Timestamp("2024-01-14 23:00", tz=LOCAL_TZ)
    assert (sample["ts_utc"] == sample["ts_local"].dt.tz_convert("UTC")).all()


def test_sample_24_rows_per_day_and_no_gaps(sample: pd.DataFrame) -> None:
    per_day = hours_per_local_day(sample)
    assert len(per_day) == 14
    assert (per_day == 24).all()
    check = check_hourly_index(pd.DatetimeIndex(sample["ts_utc"]))
    assert check["duplicated"] == [] and check["missing"] == []


def test_sample_value_ranges(sample: pd.DataFrame) -> None:
    assert (sample["pv_kw"] >= 0).all()
    assert (sample["load_kw"] > 0).all()
    assert sample["pv_kw"].max() > 0  # some sun in two weeks of January
    assert sample["price_eur_kwh"].abs().max() < 5  # EUR/kWh, not EUR/MWh


# ---- DST handling (in-memory inputs) -------------------------------------------------
def test_local_day_hours_on_dst_days() -> None:
    assert local_day_hours(dt.date(2024, 3, 31)) == 23
    assert local_day_hours(dt.date(2024, 10, 27)) == 25
    assert local_day_hours(dt.date(2024, 6, 1)) == 24


def test_load_profile_has_23_and_25_hour_days() -> None:
    load = build_load_profile(2024, annual_kwh=4500)
    local = load.index.tz_convert(LOCAL_TZ)
    per_day = pd.Series(1, index=local).groupby(local.date).size()
    assert per_day[dt.date(2024, 3, 31)] == 23
    assert per_day[dt.date(2024, 10, 27)] == 25
    assert len(load) == 8784
    assert load.sum() == pytest.approx(4500)
    assert (load > 0).all()
    assert not load.index.duplicated().any()


def test_demandlib_does_not_leak_warning_filters() -> None:
    before = list(warnings.filters)
    build_load_profile(2025, annual_kwh=1000)
    assert list(warnings.filters) == before


def test_resample_15min_to_hourly_mean_across_dst() -> None:
    # Autumn DST night 2025-10-26 in 15-min resolution: the 25-hour local day stays 25 hours.
    start = pd.Timestamp("2025-10-26 00:00", tz=LOCAL_TZ).tz_convert("UTC")
    idx = pd.date_range(start, periods=25 * 4, freq="15min")
    prices = pd.Series(np.tile([100.0, 120.0, 140.0, 160.0], 25), index=idx)  # EUR/MWh
    report = PriceReport()
    hourly = resample_prices_hourly(prices, report)
    assert len(hourly) == 25
    assert np.allclose(hourly.to_numpy(), 0.13)  # mean 130 EUR/MWh -> 0.13 EUR/kWh
    assert report.resolutions_min == {15: 100}
    assert report.incomplete_hours == []


def test_resample_detects_mixed_resolution_and_incomplete_hours() -> None:
    hourly_part = pd.Series([50.0, 60.0], index=pd.date_range("2025-09-30 22:00", periods=2, freq="h", tz="UTC"))
    quarter_part = pd.Series(
        [80.0, 80.0, 80.0], index=pd.date_range("2025-10-01 00:00", periods=3, freq="15min", tz="UTC")
    )
    report = PriceReport()
    hourly = resample_prices_hourly(pd.concat([hourly_part, quarter_part]), report)
    assert list(hourly.round(3)) == [0.05, 0.06, 0.08]
    assert report.resolutions_min[15] == 3
    assert report.incomplete_hours == [pd.Timestamp("2025-10-01 00:00", tz="UTC")]


def test_gap_detection() -> None:
    idx = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC").delete([3, 4, 7])
    check = check_hourly_index(idx)
    gaps = summarize_gaps(check["missing"])
    assert [n for _, _, n in gaps] == [2, 1]


# ---- small helpers -------------------------------------------------------------------
def test_pv_power_formula() -> None:
    gti = pd.Series([-1.0, 0.0, 500.0, 1000.0])
    assert list(pv_power_kw(gti, pv_kwp=10, performance_ratio=0.8)) == [0.0, 0.0, 4.0, 8.0]


def test_holidays() -> None:
    assert easter_sunday(2024) == dt.date(2024, 3, 31)
    assert easter_sunday(2025) == dt.date(2025, 4, 20)
    assert easter_sunday(2026) == dt.date(2026, 4, 5)
    hol = bw_holidays(2026)
    assert dt.date(2026, 4, 3) in hol  # Good Friday
    assert dt.date(2026, 6, 4) in hol  # Corpus Christi (Fronleichnam)
    assert len(hol) == 12


# ---- full processed data (skipped in CI) ---------------------------------------------
full_data = pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="processed data not downloaded")


@full_data
def test_full_data_has_negative_prices() -> None:
    df = pd.read_parquet(PROCESSED_PATH, columns=["price_eur_kwh"])
    assert (df["price_eur_kwh"] < 0).any()


@full_data
def test_full_data_dst_days_and_no_gaps() -> None:
    df = pd.read_parquet(PROCESSED_PATH)
    per_day = hours_per_local_day(df)
    expected = pd.Series([local_day_hours(d) for d in per_day.index], index=per_day.index)
    assert (per_day == expected).all()
    assert per_day[dt.date(2024, 3, 31)] == 23
    assert per_day[dt.date(2025, 10, 26)] == 25
    assert set(per_day.unique()) == {23, 24, 25}
    check = check_hourly_index(pd.DatetimeIndex(df["ts_utc"]))
    assert check["duplicated"] == [] and check["missing"] == []
    assert not df.isna().any().any()
