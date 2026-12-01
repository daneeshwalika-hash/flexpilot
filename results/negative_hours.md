# Negative day-ahead prices (DE-LU), counted from the cached data

Source: Energy-Charts day-ahead price JSON files in `data/raw/energy_charts` (also behind `data/processed/hourly_2024_2026.parquet`).
Last hour in the file: 20.11.2026 23:00. Nothing was downloaded.

## Hours with price < 0 (hourly file, local calendar year)

| Year | Hours in file | Hours price < 0 (hourly file) | Secondary figure | Difference | Hours price = 0 |
|---|---|---|---|---|---|
| 2024 | 8784 | 457 | 457 | +0 | 62 |
| 2025 | 8760 | 576 | 573 | +3 | 78 |
| 2026 (to 20.11.) | 7776 | 475 | - | - | 22 |

## Quarter-hours since the 15-min day-ahead market (01.10.2025)

| Year | Quarter-hours (since 01.10.2025) | Negative quarter-hours | Hours with >= 1 negative quarter-hour | Hours with negative hourly mean (= hourly file) |
|---|---|---|---|---|
| 2025 | 8836 | 199 | 63 | 51 |
| 2026 | 31105 | 1860 | 563 | 475 |

For 2025 this covers only 01.10.-31.12.; before that the raw data are hourly.

## Why the numbers differ

- **2024: 457 = 457**, identical (hourly market, same definition: hour price < 0).
- **2025: 576 vs 573 (+3).** The hourly file contains 525 negative hours up to 30.09. (native hourly prices) and 51 afterwards. After
  01.10.2025 the day-ahead market has 15-min products and the pipeline averages four quarter-hours to one hour (`hours with negative hourly mean`).
  The remaining 3-hour difference cannot be traced from the cached data; likely causes are the secondary source's own hour aggregation
  after the switch (e.g. a different treatment of the quarter-hours, rounding of prices to 0.00) or a snapshot of the data taken before the final
  Energy-Charts values were published. It is below 1 % and does not change any conclusion.
- **Resolution matters after the switch.** Counted per quarter-hour, 2025 (Oct-Dec) has 199 negative quarter-hours in
  63 hours with at least one negative quarter-hour, but only 51 hours with a negative hourly
  mean. A mixed count (525 hourly + 63) would give 588. For 2026 the spread is
  475 (hourly mean) vs 563 (any negative quarter-hour) vs 1860 negative quarter-hours
  (= 465 hour-equivalents).
- **2026 is a partial year** (to 20.11.); the other years are complete (2024 has 8,784 h because of the leap day).
- The model uses hourly means, so the hourly figures are what FlexPilot sees; short negative quarter-hours inside a positive hour are averaged away.
