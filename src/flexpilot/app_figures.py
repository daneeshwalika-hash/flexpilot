"""Plotly figures for the live simulator viewer (energy-flow view and live charts).

Pure functions of DataFrames / numbers, no Streamlit imports.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from flexpilot.app_support import action_label, price_levels
from flexpilot.env.flows import energy_flows

SOLAR = "#FFC93C"
BATTERY = "#2ECC71"
GRID = "#3498DB"
EXPORT = "#9B59B6"
RED = "#E74C3C"
ORANGE = "#F39C12"
LOAD = "#B8C0CC"
INK = "#E6E9F0"
MUTED = "#7F8A9E"
PANEL = "#151B2E"
COMPARE = "#5DADE2"

LEVEL_COLOURS = {"negative": RED, "cheap": BATTERY, "normal": GRID, "expensive": ORANGE}
FEE_WINDOW_SHORT = {"low": "NT (low)", "standard": "ST", "high": "HT (high)"}  # §14a Modul 3 windows
FUTURE_OPACITY = 0.22
FLOW_REF_KWH = 7.0  # flow that gets the maximum arrow width
FONT = "Inter, Segoe UI, Helvetica, Arial, sans-serif"


def soc_colour(soc_fraction: float) -> str:
    """Red -> yellow -> green gradient for a 0..1 fill level."""
    s = float(np.clip(soc_fraction, 0.0, 1.0))
    red, yellow, green = np.array([231, 76, 60]), np.array([255, 201, 60]), np.array([46, 204, 113])
    rgb = red + (yellow - red) * (s / 0.5) if s < 0.5 else yellow + (green - yellow) * ((s - 0.5) / 0.5)
    return "rgb({},{},{})".format(*np.round(rgb).astype(int))


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# ---------------------------------------------------------------------------------------
# Energy-flow view
# ---------------------------------------------------------------------------------------
NODES: dict[str, tuple[float, float]] = {"pv": (1.9, 8.3), "house": (5.0, 5.0), "grid": (8.6, 5.0)}
BAT_BODY = (4.0, 0.55, 6.0, 1.85)  # x0, y0, x1, y1
NODE_R = 0.95

# Edge: (flow key, start, end, colour). Start/end are anchor points on the node borders.
EDGES: list[tuple[str, tuple[float, float], tuple[float, float], str]] = [
    ("pv_house", (2.6, 7.6), (4.3, 5.7), SOLAR),
    ("pv_battery", (2.1, 7.35), (4.4, 2.0), SOLAR),
    ("pv_grid", (2.85, 8.15), (7.85, 5.55), EXPORT),
    ("grid_house", (7.65, 5.0), (5.95, 5.0), GRID),
    ("grid_battery", (7.95, 4.3), (6.1, 1.95), GRID),
    ("battery_house", (5.0, 1.95), (5.0, 4.05), BATTERY),
]


def _node(fig: go.Figure, x: float, y: float, emoji: str, name: str, colour: str, value: str) -> None:
    fig.add_shape(
        type="circle",
        x0=x - NODE_R, y0=y - NODE_R, x1=x + NODE_R, y1=y + NODE_R,
        fillcolor=_rgba(colour, 0.16), line={"color": colour, "width": 3},
    )  # fmt: skip
    fig.add_annotation(x=x, y=y + 0.08, text=emoji, showarrow=False, font={"size": 40})
    fig.add_annotation(
        x=x, y=y - NODE_R - 0.35, showarrow=False,
        text=f"<b>{name}</b><br><span style='color:{colour}'>{value}</span>", font={"size": 14, "color": INK},
    )  # fmt: skip


def ev_card_html(row: dict[str, Any] | None, ev_soc: float, ev_cfg: Any, schedule: Any) -> str:
    """Layer B: HTML card with the EV (🚗): at home / away, SoC bar with the target marker, charging kW and source."""
    hour = int(row["hour"]) + 1 if row else 0  # state at the end of the played hour
    home = schedule.at_home(min(hour, 23))
    charge = float(row["ev_charge_kwh"]) if row else 0.0
    pv = float(row["ev_charge_pv_kwh"]) if row else 0.0
    colour = BATTERY if home else MUTED
    trip = (f"trip {schedule.departure_hour:02d}:00 → {schedule.arrival_hour:02d}:00, {schedule.trip_kwh:.1f} kWh"
            if schedule.has_trip else "no trip today")  # fmt: skip
    short = float(row["ev_shortfall_kwh"]) if row else 0.0
    warn = f" · <span style='color:{RED}'>⚠ left {short:.1f} kWh short of target</span>" if short > 1e-6 else ""
    return (
        f"<div class='fp-card' style='margin-top:.5rem'><b>🚗 EV</b> · "
        f"<span style='color:{colour}'>{'🏠 home' if home else '🛣 away'}</span> · "
        f"charging <b>{charge:.1f} kW</b>" + (f" ({pv:.1f} from PV)" if charge > 0 else "") + f"{warn}"
        f"<div style='position:relative;height:16px;background:#0B1020;border-radius:8px;margin:.4rem 0'>"
        f"<div style='width:{100 * ev_soc:.0f}%;height:100%;border-radius:8px;background:{soc_colour(ev_soc)}'></div>"
        f"<div style='position:absolute;left:{100 * ev_cfg.target_soc:.0f}%;top:-3px;height:22px;width:2px;"
        f"background:{INK}'></div></div>"
        f"<span style='color:{MUTED};font-size:.85rem'>SoC {100 * ev_soc:.0f} % (target {100 * ev_cfg.target_soc:.0f} % "
        f"at departure) · {ev_cfg.capacity_kwh:.0f} kWh / {ev_cfg.max_power_kw:.0f} kW · {trip}</span></div>"
    )


def flow_figure(
    row: dict[str, Any] | None,
    soc: float,
    soc_min: float,
    soc_max: float,
    hour_label: str = "",
    max_power_kw: float = 5.0,
) -> go.Figure:
    """Energy-flow diagram of one played hour (``row`` = env step info) or the idle start state."""
    pv = float(row["pv_kw"]) if row else 0.0
    load = float(row["load_kw"]) if row else 0.0
    bat = float(row["battery_grid_kwh"]) if row else 0.0
    flows = energy_flows(pv, load, bat) if row else dict.fromkeys((e[0] for e in EDGES), 0.0)
    import_kwh = float(row["import_kwh"]) if row else 0.0
    export_kwh = float(row["export_kwh"]) if row else 0.0

    fig = go.Figure()
    # Arrows first so the nodes are drawn on top.
    for key, (x0, y0), (x1, y1), colour in EDGES:
        kwh = flows.get(key, 0.0)
        if key.startswith("battery"):
            colour = ORANGE  # discharge
        if kwh <= 0:
            fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1,
                          line={"color": _rgba(MUTED, 0.18), "width": 1.5, "dash": "dot"})  # fmt: skip
            continue
        width = 2.0 + 10.0 * min(kwh / FLOW_REF_KWH, 1.0)
        fig.add_annotation(
            x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", text="",
            showarrow=True, arrowhead=2, arrowsize=0.9, arrowwidth=width, arrowcolor=colour,
        )  # fmt: skip
        fig.add_annotation(
            x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=f"<b>{kwh:.2f} kWh</b>", showarrow=False,
            font={"size": 13, "color": colour}, bgcolor="rgba(11,16,32,0.85)", bordercolor=colour,
            borderwidth=1, borderpad=3,
        )  # fmt: skip

    # Nodes. Import arrows are blue, export arrows purple.
    _node(fig, *NODES["pv"], "☀️", "PV", SOLAR, f"{pv:.2f} kW")
    _node(fig, *NODES["house"], "🏠", "House", INK, f"{load:.2f} kW")
    ev_kwh = float(row.get("ev_charge_kwh", 0.0)) if row else 0.0  # Layer B: the EV is shown in its own card
    grid_value = (f"import {import_kwh:.2f} kWh" + (f" (incl. EV {ev_kwh:.1f})" if ev_kwh > 0 else "") if import_kwh > 0
                  else f"export {export_kwh:.2f} kWh" if export_kwh > 0 else "0 kWh")  # fmt: skip
    _node(fig, *NODES["grid"], "⚡", "Grid", EXPORT if export_kwh > import_kwh else GRID, grid_value)

    # Battery icon: body, cap, fill = SoC within the physical 0..100 %.
    bx0, by0, bx1, by1 = BAT_BODY
    pad = 0.08
    fill_x1 = bx0 + pad + (bx1 - bx0 - 2 * pad) * float(np.clip(soc, 0, 1))
    colour = soc_colour((soc - soc_min) / (soc_max - soc_min))
    fig.add_shape(type="rect", x0=bx0 + pad, y0=by0 + pad, x1=fill_x1, y1=by1 - pad,
                  fillcolor=colour, line={"width": 0}, layer="below")  # fmt: skip
    fig.add_shape(type="rect", x0=bx0, y0=by0, x1=bx1, y1=by1, line={"color": INK, "width": 3})
    fig.add_shape(type="rect", x0=bx1, y0=by0 + 0.42, x1=bx1 + 0.16, y1=by1 - 0.42,
                  fillcolor=INK, line={"color": INK, "width": 1})  # fmt: skip
    fig.add_annotation(x=(bx0 + bx1) / 2, y=(by0 + by1) / 2, text=f"<b>{100 * soc:.0f} %</b>",
                       showarrow=False, font={"size": 22, "color": "#0B1020"})  # fmt: skip
    fig.add_annotation(x=(bx0 + bx1) / 2, y=by0 - 0.3, text="<b>🔋 Battery</b>", showarrow=False,
                       font={"size": 14, "color": INK})  # fmt: skip

    # Action label and safety-layer badge (top right).
    label = action_label(str(row.get("mode", "")), bat, max_power_kw) if row else "Ready – press ▶ Play"
    title, _, detail = label.partition(" · ")
    label_html = f"<b>{title}</b>" + (f"<br>{detail}" if detail else "")
    act_colour = BATTERY if bat > 1e-6 else ORANGE if bat < -1e-6 else MUTED
    fig.add_annotation(
        x=9.9, y=9.0, xanchor="right", text=label_html, showarrow=False,
        font={"size": 16, "color": "#0B1020" if row else INK}, bgcolor=act_colour if row else PANEL,
        borderpad=8, bordercolor=act_colour, borderwidth=2,
    )  # fmt: skip
    if row and row.get("clipped"):
        fig.add_annotation(
            x=9.9, y=7.85, xanchor="right", showarrow=False, bgcolor=RED, borderpad=5,
            text=f"⚠ safety layer clipped (requested {row['request_kwh']:+.1f} kWh)",
            font={"size": 12, "color": "white"},
        )  # fmt: skip
    if hour_label:
        fig.add_annotation(x=0.1, y=9.8, xanchor="left", text=hour_label, showarrow=False,
                           font={"size": 16, "color": MUTED})  # fmt: skip

    fig.update_xaxes(range=[0, 10], visible=False)
    fig.update_yaxes(range=[-0.3, 10], visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(
        height=520, margin={"l": 0, "r": 0, "t": 10, "b": 0}, showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"family": FONT, "color": INK},
    )  # fmt: skip
    return fig


# ---------------------------------------------------------------------------------------
# Live charts
# ---------------------------------------------------------------------------------------
def _blocks(values: list[str]) -> list[tuple[str, int, int]]:
    """Contiguous runs (value, first_index, last_index)."""
    out: list[tuple[str, int, int]] = []
    for i, v in enumerate(values):
        if out and out[-1][0] == v:
            out[-1] = (v, out[-1][1], i)
        else:
            out.append((v, i, i))
    return out


def live_charts(
    profile: pd.DataFrame,
    selected: pd.DataFrame,
    compare: pd.DataFrame,
    selected_name: str,
    compare_name: str,
    soc_min: float,
    soc_max: float,
) -> go.Figure:
    """Four stacked panels over hours 0-23; played hours solid, future hours faint."""
    n = len(selected)
    hours = profile["hour"].to_numpy()
    played = hours < n
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.28, 0.2, 0.27, 0.25],
        subplot_titles=("💶 Buy price (€/kWh) · §14a windows", "🔋 State of charge (%)",
                        "⚡ Battery energy · ☀ PV · 🏠 load (kWh)", "📈 Cumulative cost race (€)"),
    )  # fmt: skip

    # (a) buy price bars with §14a windows.
    # Standard (ST) hours stay unshaded; low (NT) green, high (HT) red. Outside the Modul 3
    # quarters (Q2/Q3) the whole day is standard.
    windows = list(profile["window"])
    for name, first, last in _blocks(windows):
        if name == "standard":
            continue
        fill = _rgba(BATTERY, 0.09) if name == "low" else _rgba(RED, 0.10)
        # exclude_empty_subplots=False: the price bars are added after the shading, and plotly
        # would otherwise silently drop shapes on a subplot that has no trace yet.
        fig.add_vrect(x0=first - 0.5, x1=last + 0.5, fillcolor=fill, line_width=0, layer="below", row=1, col=1,
                      exclude_empty_subplots=False,
                      annotation_text=f"§14a {FEE_WINDOW_SHORT[name]}", annotation_position="top left",
                      annotation_font={"size": 10, "color": BATTERY if name == "low" else RED})  # fmt: skip
    if set(windows) == {"standard"}:
        fig.add_annotation(x=0, y=1, xref="x", yref="y domain", xanchor="left", yanchor="top", showarrow=False,
                           text="§14a Modul 3 inactive this quarter: standard fee all day",
                           font={"size": 10, "color": MUTED}, row=1, col=1)  # fmt: skip
    levels = price_levels(profile)
    fig.add_bar(
        x=hours, y=profile["buy_price"], row=1, col=1, name="buy price", showlegend=False,
        marker={"color": [LEVEL_COLOURS[lv] for lv in levels],
                "opacity": np.where(played, 1.0, FUTURE_OPACITY), "line": {"width": 0}},
        customdata=np.stack([profile["day_ahead_eur_kwh"], levels], axis=1),
        hovertemplate="%{x}:00 buy %{y:.3f} €/kWh<br>day-ahead %{customdata[0]:.3f} · %{customdata[1]}<extra></extra>",
    )  # fmt: skip
    fig.add_scatter(x=hours, y=profile["feed_in_price"], row=1, col=1, mode="lines", name="feed-in",
                    line={"color": EXPORT, "width": 2, "dash": "dot", "shape": "hv"}, showlegend=False,
                    hovertemplate="feed-in %{y:.3f} €/kWh<extra></extra>")  # fmt: skip

    # (b) SoC lines.
    for v in (soc_min, soc_max):
        fig.add_hline(y=100 * v, line={"color": MUTED, "width": 1, "dash": "dot"}, row=2, col=1)
    for hist, name, colour, dash in (
        (compare, compare_name, COMPARE, "dash"),
        (selected, selected_name, BATTERY, "solid"),
    ):
        if not hist.empty:
            fig.add_scatter(x=hist["hour"], y=100 * hist["soc"], row=2, col=1, mode="lines+markers", name=name,
                            line={"color": colour, "width": 3, "dash": dash, "shape": "spline"},
                            marker={"size": 6}, legendgroup=name,
                            hovertemplate=f"{name}: %{{y:.0f}} %<extra></extra>")  # fmt: skip

    # (c) PV area, load line (played solid, future faint) and battery bars.
    for mask, alpha, show in ((played, 1.0, True), (~played | (hours == n - 1), FUTURE_OPACITY, False)):
        if mask.any():
            fig.add_scatter(x=hours[mask], y=profile["pv_kw"][mask], row=3, col=1, mode="lines", name="PV",
                            fill="tozeroy", line={"color": _rgba(SOLAR, alpha), "width": 2},
                            fillcolor=_rgba(SOLAR, 0.35 * alpha), showlegend=False,
                            hovertemplate="PV %{y:.2f} kWh<extra></extra>")  # fmt: skip
            fig.add_scatter(x=hours[mask], y=profile["load_kw"][mask], row=3, col=1, mode="lines", name="load",
                            line={"color": _rgba(LOAD, alpha), "width": 2.5, "dash": "solid" if show else "dot"},
                            showlegend=False, hovertemplate="load %{y:.2f} kWh<extra></extra>")  # fmt: skip
    if not selected.empty:
        e = selected["battery_grid_kwh"]
        fig.add_bar(x=selected["hour"], y=e, row=3, col=1, name="battery", showlegend=False,
                    marker={"color": np.where(e >= 0, BATTERY, ORANGE)},
                    hovertemplate="battery %{y:+.2f} kWh<extra></extra>")  # fmt: skip

    # (d) cost race with the gap filled green (selected cheaper) or red (more expensive).
    if not selected.empty and not compare.empty:
        m = min(len(selected), len(compare))
        x = selected["hour"].iloc[:m].to_numpy()
        s = selected["cum_cost_eur"].iloc[:m].to_numpy()
        c = compare["cum_cost_eur"].iloc[:m].to_numpy()
        for better, colour in ((True, BATTERY), (False, RED)):
            edge = np.where(s < c, s, c) if better else np.where(s > c, s, c)
            fig.add_scatter(x=x, y=c, row=4, col=1, mode="lines", line={"width": 0}, showlegend=False,
                            hoverinfo="skip")  # fmt: skip
            fig.add_scatter(x=x, y=edge, row=4, col=1, mode="lines", line={"width": 0}, fill="tonexty",
                            fillcolor=_rgba(colour, 0.30), showlegend=False, hoverinfo="skip")  # fmt: skip
    for hist, name, colour, dash in (
        (compare, compare_name, COMPARE, "dash"),
        (selected, selected_name, BATTERY, "solid"),
    ):
        if not hist.empty:
            fig.add_scatter(x=hist["hour"], y=hist["cum_cost_eur"], row=4, col=1, mode="lines+markers", name=name,
                            line={"color": colour, "width": 3, "dash": dash}, marker={"size": 6},
                            legendgroup=name, showlegend=False,
                            hovertemplate=f"{name}: %{{y:.2f}} €<extra></extra>")  # fmt: skip
    fig.add_hline(y=0, line={"color": MUTED, "width": 1}, row=4, col=1)

    if n > 0:
        fig.add_vline(x=n - 1, line={"color": INK, "width": 1.5, "dash": "dot"}, row="all", col=1)  # type: ignore[arg-type]
    fig.update_xaxes(range=[-0.5, 23.5], tickmode="array", tickvals=list(range(0, 24, 2)),
                     ticktext=[f"{h:02d}:00" for h in range(0, 24, 2)], gridcolor="rgba(255,255,255,0.05)",
                     showticklabels=True)  # fmt: skip
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.15)")
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    fig.update_layout(
        height=980, barmode="relative", margin={"l": 10, "r": 10, "t": 60, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(21,27,46,0.55)", font={"family": FONT, "color": INK},
        legend={"orientation": "h", "y": 1.06, "x": 0, "bgcolor": "rgba(0,0,0,0)"}, hovermode="x unified",
    )  # fmt: skip
    return fig
