"""Tests for scripts/capture_screenshots.py (no browser: helpers, the chosen days and their expected card values)."""

from __future__ import annotations

import importlib.util
import socket
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from flexpilot.data.splits import PROCESSED_PATH, load_hourly, split_days

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "capture_screenshots.py"
MODELS = Path(__file__).resolve().parents[1] / "results" / "models"
needs_local = pytest.mark.skipif(
    not PROCESSED_PATH.exists() or not (MODELS / "bc_ppo_layer_b").exists(),
    reason="needs the git-ignored full data and trained models (local only)",
)


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("capture_screenshots", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_card_text_matches_viewer_format() -> None:
    m = load_script()
    assert m.card_text(0.6612) == "+0.66 €"
    assert m.card_text(-0.2) == "-0.20 €"


def test_shrink_png_keeps_aspect_and_limit(tmp_path: Path) -> None:
    m = load_script()
    rng = np.random.default_rng(0)
    big = tmp_path / "noise.png"
    Image.fromarray(rng.integers(0, 255, (400, 640, 3), dtype=np.uint8)).save(big)
    assert big.stat().st_size > 200_000
    m.shrink_png(big, max_bytes=200_000)
    w, h = Image.open(big).size
    assert big.stat().st_size <= 200_000
    assert abs(w / h - 640 / 400) < 0.01  # scaled, not cropped
    small = tmp_path / "small.png"
    Image.new("RGB", (50, 30), "black").save(small)
    before = small.read_bytes()
    m.shrink_png(small, max_bytes=200_000)
    assert small.read_bytes() == before  # already small: untouched


def test_port_in_use() -> None:
    m = load_script()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        assert m.port_in_use(s.getsockname()[1])


@needs_local
def test_chosen_days_and_expected_cards() -> None:
    m = load_script()
    val = set(split_days(load_hourly(), "val"))
    assert all(s.day in val for s in m.SHOTS)
    (a, b) = m.SHOTS
    sav_a, shield_a = m.expected_result(a)
    sav_b, shield_b = m.expected_result(b)
    assert (m.card_text(sav_a), shield_a) == ("+0.66 €", [])
    assert (m.card_text(sav_b), shield_b) == ("+0.20 €", [11])
