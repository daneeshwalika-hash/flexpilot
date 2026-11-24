"""Tests for the plot helpers."""

from __future__ import annotations

from pathlib import Path

from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.plots import plot_episode


def test_plot_episode_writes_png(tmp_path: Path) -> None:
    env = FlexHomeEnv(data=load_hourly(sample=True), split="train")
    env.reset(seed=0, options={"date": "2024-01-02"})
    env.action_space.seed(0)
    done = False
    while not done:
        *_, done, _, _ = env.step(env.action_space.sample())
    out = plot_episode(env.episode_history(), "test", tmp_path / "ep.png")
    assert out.exists() and out.stat().st_size > 20_000
