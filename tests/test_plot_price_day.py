"""Tests for scripts/plot_price_day.py (synthetic data, no network)."""

from __future__ import annotations

import datetime as dt
import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd

from flexpilot.config import load_config

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_price_day.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("plot_price_day", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic(days: int = 3) -> pd.DataFrame:
    ts = pd.date_range("2026-03-28", periods=days * 24, freq="h", tz="Europe/Berlin").tz_convert("UTC")
    df = pd.DataFrame({"ts_utc": ts, "ts_local": ts.tz_convert("Europe/Berlin")})
    df["price_eur_kwh"] = 0.1
    df["temp_c"] = 10.0
    df["pv_kw"] = 1.0
    df["load_kw"] = 0.5
    return df


def test_most_negative_day_with_tie_break() -> None:
    mod = load_script()
    df = synthetic()
    day = df["ts_local"].dt.date
    df.loc[(day == dt.date(2026, 3, 28)) & (df["ts_local"].dt.hour.between(11, 13)), "price_eur_kwh"] = -0.01
    df.loc[(day == dt.date(2026, 3, 29)) & (df["ts_local"].dt.hour.between(11, 13)), "price_eur_kwh"] = -0.05
    assert mod.most_negative_day(df, 2026) == (dt.date(2026, 3, 29), 3)


def test_plot_day_writes_png_on_dst_day(tmp_path: Path) -> None:
    mod = load_script()
    df = synthetic()
    out = mod.plot_day(df, dt.date(2026, 3, 29), 0, load_config(), tmp_path / "day.png")  # 23-hour day
    assert out.exists() and out.stat().st_size > 10_000
