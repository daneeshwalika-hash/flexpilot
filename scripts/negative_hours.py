"""Count negative day-ahead hours per year and write results/negative_hours.md (no download, cached data only)."""

from __future__ import annotations

import pandas as pd

from flexpilot.analysis.negative_hours import hourly_negative_counts, load_raw_prices, quarter_hour_counts
from flexpilot.data.loaders import PROJECT_ROOT


def main() -> None:
    hourly = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "hourly_2024_2026.parquet")
    h = hourly_negative_counts(hourly)
    q = quarter_hour_counts(load_raw_prices(PROJECT_ROOT / "data" / "raw" / "energy_charts"))
    last = pd.Timestamp(hourly["ts_local"].iloc[-1])
    print(h, q, last, sep="\n")
    secondary = {2024: 457, 2025: 573}
    rows = ["| Year | Hours in file | Hours price < 0 (hourly file) | Secondary figure | Difference | Hours price = 0 |", "|---|---|---|---|---|---|"]
    for y, r in h.iterrows():
        sec = secondary.get(int(y))
        rows.append(f"| {y}{' (to ' + last.strftime('%d.%m.') + ')' if y == last.year else ''} | {int(r.hours)} | {int(r.negative)} | "
                    f"{sec if sec else '-'} | {int(r.negative) - sec:+d} | {int(r.zero)} |" if sec else
                    f"| {y}{' (to ' + last.strftime('%d.%m.') + ')' if y == last.year else ''} | {int(r.hours)} | {int(r.negative)} | - | - | {int(r.zero)} |")
    qrows = ["| Year | Quarter-hours (since 01.10.2025) | Negative quarter-hours | Hours with >= 1 negative quarter-hour | Hours with negative hourly mean (= hourly file) |", "|---|---|---|---|---|"]
    for y, r in q.iterrows():
        qrows.append(f"| {y} | {int(r.quarter_hours)} | {int(r.negative_quarter_hours)} | {int(r.hours_with_negative_qh)} | {int(r.hours_mean_negative)} |")
    text = f"""# Negative day-ahead prices (DE-LU), counted from the cached data

Source: Energy-Charts day-ahead price JSON files in `data/raw/energy_charts` (also behind `data/processed/hourly_2024_2026.parquet`).
Last hour in the file: {last:%d.%m.%Y %H:%M}. Nothing was downloaded.

## Hours with price < 0 (hourly file, local calendar year)

{chr(10).join(rows)}

## Quarter-hours since the 15-min day-ahead market (01.10.2025)

{chr(10).join(qrows)}

For 2025 this covers only 01.10.-31.12.; before that the raw data are hourly.

## Why the numbers differ

- **2024: 457 = 457**, identical (hourly market, same definition: hour price < 0).
- **2025: 576 vs 573 (+3).** The hourly file contains 525 negative hours up to 30.09. (native hourly prices) and 51 afterwards. After
  01.10.2025 the day-ahead market has 15-min products and the pipeline averages four quarter-hours to one hour (`hours with negative hourly mean`).
  The remaining 3-hour difference cannot be traced from the cached data; likely causes are the secondary source's own hour aggregation
  after the switch (e.g. a different treatment of the quarter-hours, rounding of prices to 0.00) or a snapshot of the data taken before the final
  Energy-Charts values were published. It is below 1 % and does not change any conclusion.
- **Resolution matters after the switch.** Counted per quarter-hour, 2025 (Oct-Dec) has {int(q.loc[2025, 'negative_quarter_hours'])} negative quarter-hours in
  {int(q.loc[2025, 'hours_with_negative_qh'])} hours with at least one negative quarter-hour, but only {int(q.loc[2025, 'hours_mean_negative'])} hours with a negative hourly
  mean. A mixed count (525 hourly + {int(q.loc[2025, 'hours_with_negative_qh'])}) would give {525 + int(q.loc[2025, 'hours_with_negative_qh'])}. For 2026 the spread is
  {int(q.loc[2026, 'hours_mean_negative'])} (hourly mean) vs {int(q.loc[2026, 'hours_with_negative_qh'])} (any negative quarter-hour) vs {int(q.loc[2026, 'negative_quarter_hours'])} negative quarter-hours
  (= {q.loc[2026, 'negative_quarter_hours'] / 4:.0f} hour-equivalents).
- **2026 is a partial year** (to {last:%d.%m.}); the other years are complete (2024 has 8,784 h because of the leap day).
- The model uses hourly means, so the hourly figures are what FlexPilot sees; short negative quarter-hours inside a positive hour are averaged away.
"""
    (PROJECT_ROOT / "results" / "negative_hours.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
