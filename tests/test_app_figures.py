"""Smoke tests for the live-viewer Plotly figures."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import plotly.graph_objects as go

from flexpilot.app_figures import flow_figure, live_charts, soc_colour
from flexpilot.app_support import IdlePolicy, LiveEpisode, RandomPolicy, day_profile, make_env
from flexpilot.config import load_config
from flexpilot.data.splits import load_hourly

DATE = dt.date(2024, 1, 10)


def test_soc_colour_gradient() -> None:
    assert soc_colour(0.0) == "rgb(231,76,60)"
    assert soc_colour(0.5) == "rgb(255,201,60)"
    assert soc_colour(1.0) == "rgb(46,204,113)"


def test_figures_build_before_during_and_after_day() -> None:
    df, cfg = load_hourly(sample=True), load_config()
    prof = day_profile(df, DATE, cfg)
    sel = LiveEpisode(make_env(df, "train", cfg), RandomPolicy(), DATE, 0.5, 0)
    cmp_ = LiveEpisode(make_env(df, "train", cfg), IdlePolicy(), DATE, 0.5, 0)
    b = cfg.battery
    assert isinstance(flow_figure(None, 0.5, b.soc_min, b.soc_max), go.Figure)
    assert isinstance(live_charts(prof, pd.DataFrame(), pd.DataFrame(), "A", "B", b.soc_min, b.soc_max), go.Figure)
    for _ in range(24):
        row = sel.step()
        cmp_.step()
        flow_figure(row, sel.soc, b.soc_min, b.soc_max, "x")
    fig = live_charts(prof, sel.history(), cmp_.history(), "Random", "Idle", b.soc_min, b.soc_max)
    assert len(fig.data) > 5


def test_live_charts_shade_modul3_windows_only_in_active_quarters() -> None:
    df, cfg = load_hourly(sample=True), load_config()
    b = cfg.battery
    prof = day_profile(df, DATE, cfg)  # Modul 3 active in all quarters
    fig = live_charts(prof, pd.DataFrame(), pd.DataFrame(), "A", "B", b.soc_min, b.soc_max)
    rects = sorted((s.x0, s.x1) for s in fig.layout.shapes if s.type == "rect")
    assert rects == [(9.5, 13.5), (16.5, 21.5)]  # NT 10-14, HT 17-22 (ST unshaded)
    summer = prof.assign(window="standard")  # inactive quarter (configurable active_quarters): every hour standard
    fig = live_charts(summer, pd.DataFrame(), pd.DataFrame(), "A", "B", b.soc_min, b.soc_max)
    assert not [s for s in fig.layout.shapes if s.type == "rect"]
    assert any("inactive" in a.text for a in fig.layout.annotations)
