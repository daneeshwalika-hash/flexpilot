"""Tests for the paired bootstrap helper."""

from __future__ import annotations

import numpy as np
import pytest

from flexpilot.analysis.paired import bootstrap_ci, paired_comparison


def test_bootstrap_ci_constant_difference_is_degenerate() -> None:
    lo, hi = bootstrap_ci([-0.5] * 10)
    assert lo == pytest.approx(-0.5) and hi == pytest.approx(-0.5)


def test_bootstrap_ci_is_deterministic_and_matches_manual_resampling() -> None:
    d = np.array([1.0, 2.0, 3.0, 4.0])
    rng = np.random.default_rng(0)
    means = d[rng.integers(0, 4, size=(10_000, 4))].mean(axis=1)
    expected = tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))
    assert bootstrap_ci(d) == expected
    assert bootstrap_ci(d) == bootstrap_ci(d)  # fixed seed: repeatable
    assert 1.0 <= expected[0] < 2.5 < expected[1] <= 4.0


def test_paired_comparison_counts_and_significance() -> None:
    ref = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    agent = np.array([0.5, 0.5, 0.6, 1.001, 1.5, 0.4])  # diffs: -.5 -.5 -.4 +.001 +.5 -.6
    r = paired_comparison(agent, ref)
    assert (r.better, r.worse, r.equal) == (4, 1, 1)
    assert r.mean_diff == pytest.approx((-0.5 - 0.5 - 0.4 + 0.001 + 0.5 - 0.6) / 6)
    assert paired_comparison(ref - 0.3, ref).significant
    assert not paired_comparison(ref, ref).significant
