"""FlexPilot live simulator viewer: watch the house hour by hour, like a control room.

Run from the project root (in WSL):
    uv run streamlit run app/live_sim.py
then open http://localhost:8501 in the (Windows) browser.
"""

from __future__ import annotations

import datetime as dt
import math
import time
from typing import Any

import pandas as pd
import streamlit as st

from flexpilot.app_figures import (
    BATTERY,
    COMPARE,
    EV_COLOUR,
    EXPORT,
    GRID,
    LEVEL_COLOURS,
    MUTED,
    ORANGE,
    RED,
    SOLAR,
    ev_kpi,
    ev_view,
    flow_figure,
    live_charts,
)
from flexpilot.app_support import (
    IDLE,
    LiveEpisode,
    combined_history,
    day_profile,
    discover_policies,
    episode_summary,
    largest_spread_day,
    make_env,
    price_levels,
    savings,
)
from flexpilot.config import load_config
from flexpilot.data.loaders import PROJECT_ROOT
from flexpilot.data.splits import load_hourly, split_days

st.set_page_config(page_title="FlexPilot Live", page_icon="🔋", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #1b2550 0%, #0B1020 55%) fixed; }
.block-container { padding-top: 1.2rem; max-width: 1700px; }
.fp-header { display:flex; align-items:center; justify-content:space-between; gap:1rem;
  padding: .8rem 1.2rem; border-radius: 18px; background: linear-gradient(90deg,#151B2E,#1a2140);
  border: 1px solid rgba(255,255,255,.06); box-shadow: 0 8px 30px rgba(0,0,0,.35); }
.fp-title { font-size: 1.9rem; font-weight: 800; line-height:1.1;
  background: linear-gradient(90deg,#FFC93C,#2ECC71 45%,#3498DB 75%,#9B59B6);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.fp-sub { color:#9aa4b8; font-size: 1.0rem; margin-top:.25rem; }
.fp-clock { font-family: 'DejaVu Sans Mono', Consolas, monospace; font-size: 3.4rem; font-weight: 700;
  color: #2ECC71; text-shadow: 0 0 18px rgba(46,204,113,.55); letter-spacing: .08em;
  background:#070b16; padding: .1rem 1rem; border-radius: 12px; border:1px solid rgba(46,204,113,.35); }
.fp-clock small { font-size: .9rem; color:#7F8A9E; letter-spacing: 0; text-shadow:none; display:block;
  text-align:center; margin-top:-.4rem; }
.fp-kpis { display:grid; grid-template-columns: repeat(7, minmax(0,1fr)); gap:.7rem; margin: .9rem 0 .4rem; }
.fp-kpi { background:#151B2E; border-radius:14px; padding:.65rem .85rem; border:1px solid rgba(255,255,255,.06);
  border-top: 4px solid var(--accent); box-shadow: 0 4px 18px rgba(0,0,0,.25); }
.fp-kpi .l { color:#9aa4b8; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }
.fp-kpi .v { color: var(--accent); font-size:1.55rem; font-weight:800; margin:.1rem 0; white-space:nowrap; }
.fp-kpi .d { font-size:.8rem; color:#9aa4b8; }
.fp-kpi .d.up { color:#2ECC71; } .fp-kpi .d.down { color:#E74C3C; }
.fp-card { background:#151B2E; border-radius:16px; padding:.8rem 1rem; border:1px solid rgba(255,255,255,.06); }
.fp-summary { background: linear-gradient(135deg, rgba(46,204,113,.16), rgba(52,152,219,.12));
  border:1px solid rgba(46,204,113,.45); border-radius:18px; padding:1rem 1.3rem; margin-top:.6rem; }
.fp-summary h3 { margin: 0 0 .6rem 0; }
.fp-summary table { width:100%; border-collapse: collapse; font-size: 1.02rem; }
.fp-summary td, .fp-summary th { padding:.35rem .5rem; border-bottom:1px solid rgba(255,255,255,.07); text-align:right; }
.fp-summary td:first-child, .fp-summary th:first-child { text-align:left; color:#9aa4b8; }
.fp-pill { display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:.8rem; font-weight:700;
  margin-right:.35rem; color:#0B1020; }
section[data-testid="stSidebar"] { background: #0f1528; }
div.stButton > button { width:100%; font-weight:700; border-radius:10px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------------------
# Data (cached)
# ---------------------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading hourly data …")
def get_data() -> pd.DataFrame:
    return load_hourly()


@st.cache_data
def get_days(split: str) -> list[dt.date]:
    return split_days(get_data(), split)  # type: ignore[arg-type]


@st.cache_data
def get_best_day(split: str) -> dt.date:
    return largest_spread_day(get_data(), get_days(split))


df = get_data()
state = st.session_state
LAYER_B_CONFIG = PROJECT_ROOT / "configs" / "household_layer_b.yaml"
layer = st.sidebar.radio("Layer", ["A", "B"], horizontal=True, key="layer",
                         help="A = home battery · B = battery + electric vehicle (EV)")  # fmt: skip
cfg = load_config(LAYER_B_CONFIG) if layer == "B" else load_config()
policies = discover_policies(layer=layer)
labels = list(policies)
bat = cfg.battery


# ---------------------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------------------
def _pick_best_day() -> None:
    state.date = get_best_day(state.split)


with st.sidebar:
    st.markdown("## 🔋 FlexPilot")
    st.caption("Live home energy simulator · " + ("Layer B (battery + EV)" if layer == "B"
                                                   else "Layer A (home battery / Heimspeicher)"))  # fmt: skip
    split = st.selectbox("Split (Datensatz-Teil)", ["val", "train", "test"], key="split")
    days = get_days(split)
    if "date" not in state or state.date not in days:
        state.date = get_best_day(split)
    st.date_input("Day (Tag)", min_value=days[0], max_value=days[-1], key="date", format="DD.MM.YYYY")
    st.button("✨ Most interesting day", on_click=_pick_best_day, help="Largest day-ahead price spread in this split")
    if state.date not in days:  # e.g. a DST day inside the range
        st.warning("This day is not a complete 24-hour day (DST switch) – pick another one.")
        st.stop()

    st.divider()
    policy_name = st.selectbox("Policy (Strategie)", labels, index=0)
    compare_name = st.selectbox("Compare with (Vergleich)", labels, index=labels.index(IDLE) if IDLE in labels else 0)
    soc0 = st.slider("Start SoC (Ladezustand)", bat.soc_min, bat.soc_max, 0.5, 0.05, format="%.2f")
    noise = st.slider("Forecast noise (Prognosefehler σ)", 0.0, 0.5, float(cfg.forecast_noise), 0.01)
    speed = st.slider("Speed (s per hour)", 0.2, 2.0, 0.6, 0.1)
    seed = int(st.number_input("Seed", min_value=0, max_value=10_000, value=0, step=1))

    st.divider()
    c1, c2 = st.columns(2)
    play = c1.button("▶ Play", type="primary")
    pause = c2.button("⏸ Pause")
    c3, c4 = st.columns(2)
    step = c3.button("⏭ Step")
    reset = c4.button("⟲ Reset")


# ---------------------------------------------------------------------------------------
# Session state: two episodes (selected and compare policy) on the same day
# ---------------------------------------------------------------------------------------
params = (layer, split, state.date, policy_name, compare_name, round(soc0, 4), round(noise, 4), seed)


def new_episodes() -> None:
    eps = {}
    for role, name in (("sel", policy_name), ("cmp", compare_name)):
        env = make_env(df, split, cfg, forecast_noise=noise)
        eps[role] = LiveEpisode(env, policies[name].factory(cfg), state.date, soc0, seed)
    state.eps = eps
    state.params = params
    state.playing = False


if reset or state.get("params") != params or "eps" not in state:
    new_episodes()
if pause:
    state.playing = False
if play:
    if state.eps["sel"].done:
        new_episodes()
    state.playing = True
if step:
    state.playing = False
    state.eps["sel"].step()
    state.eps["cmp"].step()

sel: LiveEpisode = state.eps["sel"]
cmp_: LiveEpisode = state.eps["cmp"]
profile = day_profile(df, state.date, cfg)
levels = price_levels(profile)


# ---------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------
header_ph = st.empty()
kpi_ph = st.empty()
left, right = st.columns([1.0, 1.45], gap="medium")
with left:
    flow_ph = st.empty()
    info_ph = st.empty()
with right:
    charts_ph = st.empty()
summary_ph = st.empty()


def kpi(label: str, value: str, accent: str, delta: str = "", trend: str = "") -> str:
    return (f"<div class='fp-kpi' style='--accent:{accent}'><div class='l'>{label}</div>"
            f"<div class='v'>{value}</div><div class='d {trend}'>{delta or '&nbsp;'}</div></div>")  # fmt: skip


def delta(now: float, before: float | None, unit: str, fmt: str = "+.2f", good_if_up: bool = True) -> tuple[str, str]:
    if before is None:
        return "", ""
    d = now - before
    if abs(d) < 1e-9:
        return f"± 0 {unit}", ""
    arrow = "▲" if d > 0 else "▼"
    trend = "up" if (d > 0) == good_if_up else "down"
    return f"{arrow} {d:{fmt}} {unit} vs prev. hour", trend


def render() -> None:
    n = sel.hours_played
    h = n - 1 if n else 0  # hour whose values are shown
    last = sel.rows[-1] if n else None
    prev = sel.rows[-2] if n > 1 else None
    date: dt.date = state.date

    clock = f"{h:02d}:00" if n else "00:00"
    status = "▶ LIVE" if state.get("playing") else ("✔ day complete" if sel.done else "⏸ paused" if n else "ready")
    header_ph.markdown(
        f"<div class='fp-header'><div><div class='fp-title'>FlexPilot – Live Home Energy Simulator</div>"
        f"<div class='fp-sub'>📅 {date:%A, %d %B %Y} · split <b>{split}</b> · "
        f"<span style='color:{BATTERY}'>{policy_name}</span> vs <span style='color:{COMPARE}'>{compare_name}</span>"
        f" · {status}</div></div>"
        f"<div class='fp-clock'>{clock}<small>hour {n} / 24</small></div></div>",
        unsafe_allow_html=True,
    )

    # KPI cards.
    level = levels[h]
    price_colour = {"negative": RED, "cheap": BATTERY, "expensive": ORANGE}.get(level, GRID)
    buy = profile["buy_price"].iloc[h]
    d_price = delta(buy, profile["buy_price"].iloc[h - 1] if n > 1 else None, "€", "+.3f", good_if_up=False)
    soc = sel.soc
    d_soc = delta(100 * soc, 100 * prev["soc"] if prev else (100 * sel.start_soc if n else None), "pp", "+.0f")
    pv, load = profile["pv_kw"].iloc[h], profile["load_kw"].iloc[h]
    eur, pct = savings(sel.cost, cmp_.cost)
    pct_txt = "–" if math.isnan(pct) else f"{pct:+.1f} %"
    cards = [
        kpi(f"Buy price · {level}", f"{buy:.3f} €", price_colour, *d_price),
        kpi("Battery SoC", f"{100 * soc:.0f} %", BATTERY, *d_soc),
        kpi("PV ☀", f"{pv:.2f} kW", SOLAR, f"day total {profile['pv_kw'].sum():.1f} kWh"),
        kpi("Load 🏠", f"{load:.2f} kW", "#B8C0CC", f"day total {profile['load_kw'].sum():.1f} kWh"),
        kpi(f"Cost · {policy_name}", f"{sel.cost:.2f} €", BATTERY,
            f"this hour {last['cost_eur']:+.3f} €" if last else ""),
        kpi(f"Cost · {compare_name}", f"{cmp_.cost:.2f} €", COMPARE,
            f"this hour {cmp_.rows[-1]['cost_eur']:+.3f} €" if cmp_.rows else ""),
        kpi("Savings (Ersparnis)", f"{eur:+.2f} €", BATTERY if eur >= 0 else RED, pct_txt,
            "up" if eur > 0 else "down" if eur < 0 else ""),
    ]  # fmt: skip
    ev = None
    grid_style = ""
    if layer == "B":  # EV SoC card as 8th KPI, EV node in the flow diagram
        ev = ev_view(last, cfg.ev, sel.env.ev_schedule, sel.env.ev_start_soc)
        value, detail = ev_kpi(ev)
        cards.append(kpi("EV SoC 🚗" + (" 🛡" if ev["shield"] else ""), value, EV_COLOUR if ev["at_home"] else MUTED, detail))
        grid_style = " style='grid-template-columns: repeat(8, minmax(0,1fr))'"
    kpi_ph.markdown(f"<div class='fp-kpis'{grid_style}>{''.join(cards)}</div>", unsafe_allow_html=True)

    hour_label = f"{h:02d}:00–{h + 1:02d}:00 · {policy_name}" if n else policy_name
    flow_ph.plotly_chart(flow_figure(last, soc, bat.soc_min, bat.soc_max, hour_label, bat.max_power_kw, ev=ev),
                         width="stretch", key=f"flow_{n}_{time.monotonic_ns()}",
                         config={"displayModeBar": False})  # fmt: skip
    pills = "".join(f"<span class='fp-pill' style='background:{c}'>{k}</span>" for k, c in LEVEL_COLOURS.items())
    info_ph.markdown(
        f"<div class='fp-card'><b>Price level</b> (vs. this day's terciles): {pills}<br>"
        f"<span style='color:{MUTED};font-size:.85rem'>Arrow width ∝ kWh this hour · "
        f"<span style='color:{GRID}'>blue = import</span> · <span style='color:{EXPORT}'>purple = export</span> · "
        f"<span style='color:{ORANGE}'>orange = discharge</span> · §14a EnWG windows shaded in the price chart · "
        f"battery {bat.capacity_kwh:.0f} kWh / {bat.max_power_kw:.0f} kW, SoC {100 * bat.soc_min:.0f}–"
        f"{100 * bat.soc_max:.0f} %</span></div>",
        unsafe_allow_html=True,
    )
    sched = sel.env.ev_schedule
    ev_chart = ({"target_soc": cfg.ev.target_soc, "departure_hour": sched.departure_hour,
                 "arrival_hour": sched.arrival_hour} if layer == "B" else None)  # fmt: skip
    fig = live_charts(profile, sel.history(), cmp_.history(), policy_name, compare_name, bat.soc_min, bat.soc_max,
                      ev=ev_chart)  # fmt: skip
    charts_ph.plotly_chart(fig, width="stretch", key=f"charts_{n}_{time.monotonic_ns()}",
                           config={"displayModeBar": False})  # fmt: skip


def render_summary() -> None:
    hs, hc = sel.history(), cmp_.history()
    s, c = episode_summary(hs, bat.capacity_kwh), episode_summary(hc, bat.capacity_kwh)
    eur, pct = savings(s["cost_eur"], c["cost_eur"])
    adj_eur, adj_pct = savings(s["adjusted_cost_eur"], c["adjusted_cost_eur"])
    pct_txt = "–" if math.isnan(pct) else f"{pct:+.1f} %"
    adj_txt = "–" if math.isnan(adj_pct) else f"{adj_pct:+.1f} %"
    colour = BATTERY if eur >= 0 else RED
    rows: list[tuple[str, Any, Any]] = [
        ("Electricity bill (Stromrechnung)", f"{s['cost_eur']:.2f} €", f"{c['cost_eur']:.2f} €"),
        ("Bill + wear − value of stored-energy change", f"{s['adjusted_cost_eur']:.2f} €",
         f"{c['adjusted_cost_eur']:.2f} €"),
        ("Battery cycles (Vollzyklen)", f"{s['cycles']:.2f}", f"{c['cycles']:.2f}"),
        ("kWh bought at negative prices", f"{s['kwh_bought_negative']:.2f}", f"{c['kwh_bought_negative']:.2f}"),
        ("Grid import / export (kWh)", f"{s['import_kwh']:.1f} / {s['export_kwh']:.1f}",
         f"{c['import_kwh']:.1f} / {c['export_kwh']:.1f}"),
        ("Safety-layer clips", f"{s['clipped_steps']:.0f}", f"{c['clipped_steps']:.0f}"),
    ]  # fmt: skip
    if layer == "B":
        rows += [("EV charged (kWh, wallbox)", f"{s['ev_charge_kwh']:.1f}", f"{c['ev_charge_kwh']:.1f}"),
                 ("EV shortfall at departure (kWh)", f"{s['ev_shortfall_kwh']:.1f}", f"{c['ev_shortfall_kwh']:.1f}"),
                 ("🛡 Shield overrides (hours)", f"{s['shield_overrides']:.0f}", f"{c['shield_overrides']:.0f}")]  # fmt: skip
    body = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{d}</td></tr>" for a, b, d in rows)
    with summary_ph.container():
        st.markdown(
            f"<div class='fp-summary'><h3>🏁 End of day · {state.date:%a %d.%m.%Y}</h3>"
            f"<div style='font-size:1.5rem;font-weight:800;color:{colour};margin-bottom:.5rem'>"
            f"{policy_name} saves {eur:+.2f} € ({pct_txt}) vs {compare_name}"
            f"<span style='font-size:.95rem;color:#9aa4b8;font-weight:500'> · adjusted for stored energy: "
            f"{adj_eur:+.2f} € ({adj_txt})</span></div>"
            f"<table><tr><th></th><th style='color:{BATTERY}'>{policy_name}</th>"
            f"<th style='color:{COMPARE}'>{compare_name}</th></tr>{body}</table></div>",
            unsafe_allow_html=True,
        )
        csv = combined_history({policy_name: hs, compare_name: hc}).to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Download episode history (CSV)", csv, file_name=f"flexpilot_{state.date}.csv",
                           mime="text/csv")  # fmt: skip


# ---------------------------------------------------------------------------------------
# Animation loop: each hour = one env step of both policies, then sleep.
# A click on Pause (or any widget) stops this run; session_state keeps the progress.
# ---------------------------------------------------------------------------------------
if state.playing:
    while not sel.done:
        sel.step()
        cmp_.step()
        if sel.done:
            state.playing = False
        render()
        time.sleep(speed)
    state.playing = False
render()
if sel.done:
    render_summary()
