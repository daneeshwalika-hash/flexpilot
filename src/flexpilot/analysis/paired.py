"""Paired comparison of two strategies over the same days (bootstrap CI over days)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

EQUAL_TOL_EUR = 0.005  # |difference| below this counts as "equal" (half a cent per day)


@dataclass(frozen=True)
class PairedResult:
    """agent - reference per day (EUR/day; negative = the agent is cheaper)."""

    mean_diff: float
    ci_low: float
    ci_high: float
    better: int
    worse: int
    equal: int

    @property
    def significant(self) -> bool:
        """The 95 % CI does not contain 0."""
        return self.ci_low > 0 or self.ci_high < 0


def bootstrap_ci(
    diffs: npt.ArrayLike, n_resamples: int = 10_000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean of ``diffs``, resampling days with replacement (fixed seed)."""
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_resamples, len(d)))
    means = d[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def paired_comparison(
    agent: npt.ArrayLike, reference: npt.ArrayLike, n_resamples: int = 10_000, seed: int = 0, tol: float = EQUAL_TOL_EUR
) -> PairedResult:
    """Per-day paired difference agent - reference: mean, bootstrap CI and better/worse/equal day counts."""
    diff = np.asarray(agent, dtype=float) - np.asarray(reference, dtype=float)
    if diff.shape[0] == 0:
        raise ValueError("no days to compare")
    lo, hi = bootstrap_ci(diff, n_resamples=n_resamples, seed=seed)
    return PairedResult(
        mean_diff=float(diff.mean()), ci_low=lo, ci_high=hi,
        better=int((diff < -tol).sum()), worse=int((diff > tol).sum()), equal=int((np.abs(diff) <= tol).sum()),
    )  # fmt: skip
