"""Download, cache and combine all public FlexPilot input data into one hourly table.

Usage:
    uv run python scripts/download_data.py            # use cached raw files where present
    uv run python scripts/download_data.py --force    # re-download everything
    uv run python scripts/download_data.py --end 2026-11-20
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
from pathlib import Path

import pandas as pd

from flexpilot.config import DEFAULT_CONFIG_PATH, load_config
from flexpilot.data.loaders import (
    LOCAL_TZ,
    PROCESSED_PATH,
    RAW_DIR,
    SAMPLE_PATH,
    annual_summary,
    build_hourly_table,
    default_period,
    make_sample,
)

PV_YIELD_RANGE = (850.0, 1250.0)  # plausible kWh/kWp per year in southern Germany


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="household YAML config")
    parser.add_argument(
        "--start", type=dt.date.fromisoformat, default=None, help="first local day (default 2024-01-01)"
    )
    parser.add_argument(
        "--end", type=dt.date.fromisoformat, default=None, help="last local day (default today - 4 days)"
    )
    parser.add_argument("--force", action="store_true", help="re-download raw files even if cached")
    return parser.parse_args()


def local_midnight_utc(day: dt.date) -> pd.Timestamp:
    """UTC instant of local (Europe/Berlin) midnight at the start of ``day``."""
    return pd.Timestamp(day).tz_localize(LOCAL_TZ).tz_convert("UTC")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    cfg = load_config(args.config)

    start, end = default_period()
    if args.start is not None:
        start = local_midnight_utc(args.start)
    if args.end is not None:
        end = local_midnight_utc(args.end + dt.timedelta(days=1))
    print(
        f"Location {cfg.location.name} ({cfg.location.lat}, {cfg.location.lon}), PV {cfg.pv_kwp} kWp, "
        f"PR {cfg.pv_performance_ratio}, base load {cfg.base_load_kwh_per_year:.0f} kWh/a"
    )
    print(f"Requested period (UTC): {start} .. {end} (exclusive)")

    df, report = build_hourly_table(cfg, start, end, RAW_DIR, force=args.force)

    # ---- data quality report -----------------------------------------------------
    pr = report.prices
    print(f"Price resolutions seen (minutes -> samples): {dict(sorted(pr.resolutions_min.items()))}")
    if pr.fallback_months:
        print(f"SMARD fallback used for months: {', '.join(pr.fallback_months)}")
    if pr.incomplete_hours:
        print(
            f"WARNING: {len(pr.incomplete_hours)} price hours had fewer sub-hourly samples than expected, "
            f"e.g. {pr.incomplete_hours[:3]}"
        )
    print(f"Rows per source: {report.source_rows}")
    if report.duplicated:
        print(f"WARNING: {len(report.duplicated)} duplicated hours, e.g. {report.duplicated[:3]}")
    if report.gaps:
        print(f"WARNING: {len(report.gaps)} gaps in the joined hourly table:")
        for first, last, n in report.gaps:
            print(f"  {first} .. {last} ({n} h)")
    else:
        print("No duplicated or missing hours in the joined table.")

    # ---- outputs ---------------------------------------------------------------------
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_PATH, index=False)
    sample = make_sample(df)
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(SAMPLE_PATH, index=False)
    print(f"Wrote {PROCESSED_PATH} ({len(df)} rows) and {SAMPLE_PATH} ({len(sample)} rows)")

    # ---- per-year summary ------------------------------------------------------------
    summary = annual_summary(df, cfg.pv_kwp)
    with pd.option_context("display.width", 140, "display.float_format", "{:.4f}".format):
        print(summary.to_string(formatters={"pv_kwh_per_kwp": "{:.0f}".format, "load_kwh": "{:.0f}".format}))
    for year, row in summary.iterrows():
        lo, hi = PV_YIELD_RANGE
        y = row["pv_kwh_per_kwp"]
        # A partial year can only grow, so it is checked against the upper bound only.
        if y > hi or (row["complete"] and y < lo):
            print(f"WARNING: PV yield {year} = {y:.0f} kWh/kWp is outside the plausible range {lo:.0f}-{hi:.0f}")
        if not row["complete"]:
            print(f"Note: {year} is a partial year ({int(row['rows'])} h); PV yield and load are year-to-date.")
    print(f"First timestamp: {df['ts_utc'].iloc[0]} UTC = {df['ts_local'].iloc[0]}")
    print(f"Last timestamp:  {df['ts_utc'].iloc[-1]} UTC = {df['ts_local'].iloc[-1]}")


if __name__ == "__main__":
    main()
