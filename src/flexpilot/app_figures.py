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


EV_COLOUR = "#00CEC9"
# Layer B: the EV node sits above the house between PV and grid; arrows PV -> EV and grid -> EV.
EV_NODE = (5.6, 8.65)
EV_EDGES: list[tuple[str, tuple[float, float], tuple[float, float], str]] = [
    ("pv_ev", (2.85, 8.5), (4.6, 8.65), SOLAR),
    ("grid_ev", (8.15, 5.85), (6.35, 7.95), GRID),
]


def ev_view(row: dict[str, Any] | None, ev_cfg: Any, schedule: Any, start_soc: float) -> dict[str, Any]:
    """What the EV node and the EV KPI card show: SoC, home / away, charging, departure or return hour.

    ``row`` is the last played hour (None before the first step), ``start_soc`` the EV SoC at 00:00.
    """
    hour = int(row["hour"]) if row else 0  # the hour shown (the one just played)
    next_hour = hour + 1 if row else 0
    home = bool(row["ev_at_home"]) if row else True
    away_now = (not home) if row else False
    dep, arr = schedule.departure_hour, schedule.arrival_hour
    return {
        "soc": float(row["ev_soc"]) if row else float(start_soc),
        "target_soc": float(ev_cfg.target_soc),
        "at_home": home,
        "charge_kwh": float(row["ev_charge_kwh"]) if row else 0.0,
        "pv_kwh": float(row["ev_charge_pv_kwh"]) if row else 0.0,
        "grid_kwh": float(row["ev_charge_grid_kwh"]) if row else 0.0,
        "departs": dep if (dep is not None and dep >= next_hour and not away_now) else None,
        "returns": arr if (arr is not None and away_now) else None,
        "shield": bool(row.get("shield_override", False)) if row else False,
        "max_power_kw": float(ev_cfg.max_power_kw),
    }


def ev_kpi(view: dict[str, Any]) -> tuple[str, str]:
    """(value, detail) of the "EV SoC" KPI card: SoC %, target and departure / return."""
    when = (f"departs {view['departs']:02d}:00" if view["departs"] is not None
            else f"away, back ~{view['returns']:02d}:00" if view["returns"] is not None else "home")  # fmt: skip
    return f"{100 * view['soc']:.0f} %", f"target {100 * view['target_soc']:.0f} % · {when}"


def flow_figure(
    row: dict[str, Any] | None,
    soc: float,
    soc_min: float,
    soc_max: float,
    hour_label: str = "",
    max_power_kw: float = 5.0,
    ev: dict[str, Any] | None = None,
) -> go.Figure:
    """Energy-flow diagram of one played hour (``row`` = env step info) or the idle start state.

    Layer B: ``ev`` (see ``ev_view``) adds the EV node with the arrows PV -> EV and grid -> EV. The existing flows are
    adjusted so that everything adds up: PV export is reduced by the PV energy the EV takes, and the grid import is
    house + battery charge + EV from the grid.
    """
    pv = float(row["pv_kw"]) if row else 0.0
    load = float(row["load_kw"]) if row else 0.0
    bat = float(row["battery_grid_kwh"]) if row else 0.0
    flows = energy_flows(pv, load, bat) if row else dict.fromkeys((e[0] for e in EDGES), 0.0)
    if ev is not None:
        flows["pv_grid"] = max(flows.get("pv_grid", 0.0) - ev["pv_kwh"], 0.0)
        flows["pv_ev"], flows["grid_ev"] = ev["pv_kwh"], ev["grid_kwh"]
    import_kwh = float(row["import_kwh"]) if row else 0.0
    export_kwh = float(row["export_kwh"]) if row else 0.0

    fig = go.Figure()
    # Arrows first so the nodes are drawn on top.
    for key, (x0, y0), (x1, y1), colour in EDGES + (EV_EDGES if ev is not None else []):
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
    if ev is not None:
        away = not ev["at_home"]
        ev_colour = MUTED if away else EV_COLOUR
        if away:
            value = f"away (back ~{ev['returns']:02d}:00)" if ev["returns"] is not None else "away"
        else:
            depart = f"<br>departs {ev['departs']:02d}:00" if ev["departs"] is not None else ""
            value = f"{ev['charge_kwh']:.1f} kW · {100 * ev['soc']:.0f} %{depart}"
        _node(fig, *EV_NODE, "🚗", "EV", ev_colour, value)
        if ev["shield"]:
            fig.add_annotation(x=EV_NODE[0], y=9.95, text="🛡 <b>shield: FAST</b>", showarrow=False, bgcolor=ORANGE,
                               borderpad=4, font={"size": 13, "color": "#0B1020"})  # fmt: skip
    grid_value = (f"import {import_kwh:.2f} kWh" if import_kwh > 0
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
    ev: dict[str, Any] | None = None,
) -> go.Figure:
    """Four stacked panels over hours 0-23; played hours solid, future hours faint.

    Layer B: ``ev`` = {"target_soc", "departure_hour", "arrival_hour"} adds the EV SoC to the SoC panel (target dashed, away
    hours shaded, a shield marker in hours the safety shield overrode the policy) and the EV charging to the energy panel.
    """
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
    # quarters (config: active_quarters) the whole day is standard.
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

    if ev is not None:
        fig.add_hline(y=100 * ev["target_soc"], line={"color": EV_COLOUR, "width": 1.5, "dash": "dash"}, row=2, col=1,
                      annotation_text="EV target", annotation_position="bottom right",
                      annotation_font={"size": 10, "color": EV_COLOUR})  # fmt: skip
        if ev["departure_hour"] is not None:
            fig.add_vrect(x0=ev["departure_hour"] - 0.5, x1=ev["arrival_hour"] - 0.5, fillcolor=_rgba(MUTED, 0.16),
                          line_width=0, layer="below", row=2, col=1, annotation_text="EV away",
                          annotation_position="top left", annotation_font={"size": 10, "color": MUTED},
                          exclude_empty_subplots=False)  # fmt: skip
        for hist, name, dash, width in ((compare, compare_name, "dot", 2), (selected, selected_name, "solid", 3)):
            if not hist.empty and "ev_soc" in hist:
                fig.add_scatter(x=hist["hour"], y=100 * hist["ev_soc"], row=2, col=1, mode="lines+markers",
                                name=f"EV · {name}", line={"color": EV_COLOUR, "width": width, "dash": dash},
                                marker={"size": 5}, legendgroup=f"ev-{name}",
                                hovertemplate=f"EV ({name}): %{{y:.0f}} %<extra></extra>")  # fmt: skip
        if not selected.empty and "shield_override" in selected:
            hit = selected[selected["shield_override"]]
            if not hit.empty:
                fig.add_scatter(x=hit["hour"], y=100 * hit["ev_soc"], row=2, col=1, mode="text", text="🛡",
                                textfont={"size": 18}, name="safety shield", showlegend=False,
                                hovertemplate="🛡 shield forced FAST<extra></extra>")  # fmt: skip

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

    if ev is not None and not selected.empty and "ev_charge_kwh" in selected:
        fig.add_bar(x=selected["hour"], y=selected["ev_charge_kwh"], row=3, col=1, name="EV charging", showlegend=False,
                    marker={"color": EV_COLOUR}, hovertemplate="EV charging %{y:.2f} kWh<extra></extra>")  # fmt: skip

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
