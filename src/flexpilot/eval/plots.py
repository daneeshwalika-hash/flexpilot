"""Plots for results and analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: render to file only

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Reference palette; text stays in neutral ink.
PRICE_POS = "#2a78d6"
PRICE_NEG = "#e34948"
FEED_IN = "#0b0b0b"
SOC = "#2a78d6"
CHARGE = "#008300"
DISCHARGE = "#eb6834"
PV = "#eda100"
LOAD = "#6250d6"
INK_2 = "#52514e"


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_2)
    ax.grid(axis="y", color="#e4e3df", lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def plot_episode(
    df: pd.DataFrame,
    title: str,
    path: str | Path,
    soc_min: float | None = None,
    soc_max: float | None = None,
) -> Path:
    """Three stacked panels of one episode (from FlexHomeEnv.episode_history()).

    (1) buy price bars (red where day-ahead < 0) and feed-in price; (2) SoC in % with limits;
    (3) grid-side battery energy (green charge, orange discharge) with PV and load.
    The footer shows the cost of the day.
    """
    soc_min = soc_min if soc_min is not None else df.attrs.get("soc_min")
    soc_max = soc_max if soc_max is not None else df.attrs.get("soc_max")
    x = np.arange(len(df))
    hours = df["hour"].to_numpy()

    fig, (ax_p, ax_s, ax_e) = plt.subplots(
        3, 1, figsize=(11, 9), sharex=True, height_ratios=[3, 2, 3], layout="constrained"
    )
    for ax in (ax_p, ax_s, ax_e):
        _style(ax)

    # (1) Prices.
    colors = np.where(df["day_ahead_eur_kwh"] < 0, PRICE_NEG, PRICE_POS)
    ax_p.bar(x, df["buy_price"], width=0.8, color=colors, zorder=2)
    ax_p.step(x, df["feed_in_price"], where="mid", color=FEED_IN, lw=1.5, zorder=3)
    ax_p.axhline(0, color=INK_2, lw=0.8)
    ax_p.set_ylabel("Price (€/kWh)")
    ax_p.legend(
        handles=[
            Patch(color=PRICE_POS, label="Buy price"),
            Patch(color=PRICE_NEG, label="Buy price (day-ahead < 0)"),
            Line2D([], [], color=FEED_IN, lw=1.5, label="Feed-in price"),
        ],
        loc="upper left",
        fontsize=8,
        frameon=False,
        ncols=3,
    )
    ax_p.set_ylim(top=ax_p.get_ylim()[1] * 1.15)

    # (2) State of charge: value at the start of each hour plus the final value at 24:00.
    soc_x = np.append(x - 0.5, len(df) - 0.5)
    soc_y = np.append(df["soc_before"].to_numpy(), df["soc"].iloc[-1]) * 100
    ax_s.plot(soc_x, soc_y, color=SOC, lw=2, marker="o", ms=3, zorder=3, label="SoC")
    for lim, name in ((soc_min, "min"), (soc_max, "max")):
        if lim is not None:
            ax_s.axhline(lim * 100, color=INK_2, lw=1, ls="--", zorder=2)
            ax_s.text(len(df) - 0.4, lim * 100, f"SoC {name}", va="center", fontsize=8, color=INK_2)
    ax_s.set_ylim(0, 100)
    ax_s.set_ylabel("SoC (%)")

    # (3) Battery energy and household flows.
    e = df["battery_grid_kwh"].to_numpy()
    ax_e.bar(x, np.where(e > 0, e, 0), width=0.8, color=CHARGE, zorder=2, label="Charge")
    ax_e.bar(x, np.where(e < 0, e, 0), width=0.8, color=DISCHARGE, zorder=2, label="Discharge")
    ax_e.plot(x, df["pv_kw"], color=PV, lw=2, zorder=3, label="PV")
    ax_e.plot(x, df["load_kw"], color=LOAD, lw=2, zorder=3, label="Load")
    ax_e.axhline(0, color=INK_2, lw=0.8)
    ax_e.set_ylabel("Energy (kWh) / power (kW)")
    ax_e.legend(loc="upper left", fontsize=8, frameon=False, ncols=4)
    lo, hi = ax_e.get_ylim()
    ax_e.set_ylim(lo, hi + 0.15 * (hi - lo))

    ax_e.set_xticks(x)
    ax_e.set_xticklabels([f"{h:02d}" for h in hours], fontsize=8)
    ax_e.set_xlim(-0.5, len(df) - 0.5)
    ax_e.set_xlabel("Hour (Europe/Berlin)")

    energy_cost = df["cost_eur"].sum()
    wear = df["wear_eur"].sum()
    correction = df["terminal_correction_eur"].sum()
    footer = (
        f"Total cost of the day: {energy_cost:.2f} €   |   battery wear {wear:.2f} €   |   "
        f"value of stored-energy change {correction:+.2f} €   |   episode return {df['reward'].sum():.2f}"
    )
    fig.suptitle(title, fontsize=13)
    fig.supxlabel(footer, fontsize=9, color=INK_2)
    fig.align_ylabels([ax_p, ax_s, ax_e])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
