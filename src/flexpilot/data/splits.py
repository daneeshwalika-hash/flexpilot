"""Train / validation / test split of the hourly table into complete local days.

A day is complete when it has 24 rows from 00:00 to 23:00 Europe/Berlin. The two DST days per
year (23 h in spring, 25 h in autumn, Zeitumstellung) are skipped so every episode has 24 steps.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Literal

import pandas as pd

from flexpilot.data.loaders import PROCESSED_PATH, SAMPLE_PATH

Split = Literal["train", "val", "test", "all"]

# Inclusive local date ranges; None = open end.
SPLITS: dict[str, tuple[dt.date, dt.date | None]] = {
    "train": (dt.date(2024, 1, 1), dt.date(2025, 9, 30)),
    "val": (dt.date(2025, 10, 1), dt.date(2025, 12, 31)),
    "test": (dt.date(2026, 1, 1), None),
    "all": (dt.date(1900, 1, 1), None),
}


def load_hourly(path: str | Path | None = None, sample: bool = False) -> pd.DataFrame:
    """Load the processed hourly table (or the committed 14-day sample), sorted by ts_utc."""
    path = Path(path) if path is not None else (SAMPLE_PATH if sample else PROCESSED_PATH)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run scripts/download_data.py first")
    return pd.read_parquet(path).sort_values("ts_utc").reset_index(drop=True)


def complete_days(df: pd.DataFrame) -> list[dt.date]:
    """Local days with exactly 24 rows covering hours 0..23 (skips DST days and partial days)."""
    local = df["ts_local"]
    hours = local.dt.hour.groupby(local.dt.date).agg(list)
    return sorted(d for d, h in hours.items() if h == list(range(24)))


def split_days(df: pd.DataFrame, split: Split) -> list[dt.date]:
    """Complete local days of the given split ("train", "val", "test" or "all")."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; choose from {list(SPLITS)}")
    first, last = SPLITS[split]
    return [d for d in complete_days(df) if d >= first and (last is None or d <= last)]
