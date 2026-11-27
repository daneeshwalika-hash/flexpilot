"""Plot the 2026 day with the most negative-price hours: price, PV, load and §14a grid-fee windows.

The §14a Modul 3 windows (NT/ST/HT) apply only in the config's active quarters (all four with the
Netze BW 2026 tariff); on a day in an inactive quarter every hour is standard.

Usage:
    uv run python scripts/plot_price_day.py [--year 2026] [--out results/figures/price_day_2026.png]
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: render to file only

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from flexpilot.config import DEFAULT_CONFIG_PATH, HouseholdConfig, load_config, quarter_of_month  # noqa: E402
from flexpilot.data.loaders import PROCESSED_PATH, PROJECT_ROOT  # noqa: E402

DEFAULT_OUT = PROJECT_ROOT / "results" / "figures" / "price_day_2026.png"

# Colors (reference palette): price blue / red when negative, PV orange, load aqua.
PRICE_POS = "#2a78d6"
PRICE_NEG = "#e34948"
PV_COLOR = "#eb6834"
LOAD_COLOR = "#1baf7a"
TEXT_SECONDARY = "#52514e"
# Grid-fee windows: neutral grays, darker = more expensive (no hue, so they never compete with the data).
FEE_SHADES = {"low": "#f3f3f1", "standard": "#e4e3df", "high": "#cfcdc7"}
FEE_SHORT = {"low": "NT", "standard": "ST", "high": "HT"}


def most_negative_day(df: pd.DataFrame, year: int) -> tuple[dt.date, int]:
    """Local day in ``year`` with the most negative-price hours.

    Ties are broken by the lowest summed price (the "most negative" day among equals).
    """
    local = df["ts_local"]
    sub = df[local.dt.year == year]
    if sub.empty:
        raise ValueError(f"No data for {year}")
    day = sub["ts_local"].dt.date
    stats = pd.DataFrame(
        {
            "neg_hours": (sub["price_eur_kwh"] < 0).groupby(day).sum(),
            "price_sum": sub["price_eur_kwh"].groupby(day).sum(),
        }
    )
    best = stats.sort_values(["neg_hours", "price_sum"], ascending=[False, True]).iloc[0]
    return best.name, int(best["neg_hours"])


def fee_window_for_hour(cfg: HouseholdConfig, hour: int, month: int) -> str:
    """§14a Modul 3 window (low/standard/high) of a local hour; always standard outside the active quarters."""
    return cfg.grid_fee.window_for(hour, month)


def shade_fee_windows(ax: plt.Axes, hours: pd.Series, month: int, cfg: HouseholdConfig) -> None:
    """Shade each hour slot with the gray of its §14a grid-fee window."""
    for i, h in enumerate(hours):
        ax.axvspan(i - 0.5, i + 0.5, color=FEE_SHADES[fee_window_for_hour(cfg, h, month)], zorder=0, lw=0)


def label_fee_windows(ax: plt.Axes, hours: pd.Series, month: int, cfg: HouseholdConfig) -> None:
    """Write the window name centred above each contiguous §14a window (fees are in the legend)."""
    prev, start = None, 0
    for i, h in enumerate([*hours, -1]):
        name = fee_window_for_hour(cfg, h, month) if h >= 0 else None
        if name != prev and prev is not None:
            ax.text(
                (start + i - 1) / 2,
                1.01,
                FEE_SHORT[prev],
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8,
                color=TEXT_SECONDARY,
            )
            start = i
        prev = name


def plot_day(df: pd.DataFrame, day: dt.date, n_neg: int, cfg: HouseholdConfig, out: Path) -> Path:
    """Two stacked panels sharing the hour axis: price bars on top, PV and load below.

    Both panels carry the §14a grid-fee windows as background shading.
    """
    d = df[df["ts_local"].dt.date == day].reset_index(drop=True)
    x = range(len(d))  # one slot per real hour, so 23/25-hour DST days are drawn correctly
    hours = d["ts_local"].dt.hour
    month = day.month

    fig, (ax_p, ax_kw) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, height_ratios=[3, 2], layout="constrained")
    for ax in (ax_p, ax_kw):
        shade_fee_windows(ax, hours, month, cfg)
        ax.grid(axis="y", color="white", lw=0.8, zorder=1)
        ax.axhline(0, color=TEXT_SECONDARY, lw=0.8, zorder=3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT_SECONDARY)
    label_fee_windows(ax_p, hours, month, cfg)

    # Top panel: day-ahead price.
    prices = d["price_eur_kwh"]
    ax_p.bar(x, prices, width=0.8, color=[PRICE_NEG if p < 0 else PRICE_POS for p in prices], zorder=2)
    ax_p.set_ylabel("Day-ahead price (€/kWh)")
    fee_handles = [
        Patch(
            facecolor=c,
            edgecolor=TEXT_SECONDARY,
            lw=0.5,
            label=f"§14a {FEE_SHORT[n]} ({n}): {100 * getattr(cfg.grid_fee, n).eur_per_kwh:.2f} ct/kWh",
        )
        for n, c in FEE_SHADES.items()
    ]
    # An invisible spacer keeps the three fee windows together in the second legend column.
    price_handles = [
        Patch(color=PRICE_POS, label="Price ≥ 0"),
        Patch(color=PRICE_NEG, label="Price < 0"),
        Patch(alpha=0, label=" "),
    ]
    quarter = quarter_of_month(month)
    active = quarter in cfg.grid_fee.active_quarters
    title = f"§14a Modul 3 (Q{quarter}: {'active' if active else 'inactive, standard all day'})"
    ax_p.legend(handles=[*price_handles, *fee_handles], loc="upper left", fontsize=8, frameon=False, ncols=2,
                title=title, title_fontsize=8, alignment="left")  # fmt: skip

    # Bottom panel: PV generation and household base load.
    ax_kw.plot(x, d["pv_kw"], color=PV_COLOR, lw=2, label="PV", zorder=4)
    ax_kw.plot(x, d["load_kw"], color=LOAD_COLOR, lw=2, label="Base load", zorder=4)
    ax_kw.set_ylim(0, max(d["pv_kw"].max(), d["load_kw"].max()) * 1.15)
    ax_kw.set_ylabel("Power (kW)")
    ax_kw.legend(loc="upper left", fontsize=8, frameon=False)

    ax_kw.set_xticks(list(x))
    ax_kw.set_xticklabels([f"{h:02d}" for h in hours], fontsize=8)
    ax_kw.set_xlim(-0.5, len(d) - 0.5)
    ax_kw.set_xlabel("Hour (Europe/Berlin)")

    fig.suptitle(f"{day:%A, %d %B %Y}: {n_neg} hours with negative day-ahead price", fontsize=13)
    fig.align_ylabels([ax_p, ax_kw])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = pd.read_parquet(args.data)
    day, n_neg = most_negative_day(df, args.year)
    d = df[df["ts_local"].dt.date == day]
    print(
        f"{day}: {n_neg} negative hours, min price {d['price_eur_kwh'].min():.4f} €/kWh, "
        f"PV {d['pv_kw'].sum():.1f} kWh, load {d['load_kw'].sum():.1f} kWh"
    )
    print(f"Saved {plot_day(df, day, n_neg, cfg, args.out)}")


if __name__ == "__main__":
    main()
