"""Tests for the project brain (registry, leaderboard, test-split guard, val_unseen)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from flexpilot import brain
from flexpilot.baselines.rules import IdlePolicy
from flexpilot.config import load_config
from flexpilot.data.loaders import PROCESSED_PATH
from flexpilot.data.splits import load_hourly
from flexpilot.env import FlexHomeEnv
from flexpilot.eval.evaluate import evaluate, evaluate_with_hours, fixed_val_days, unseen_val_days


def _metrics(cost: float) -> dict[str, float]:
    return {"cost_eur_day_mean": cost, "cost_eur_day_std": 0.1, "std_over": "days", "opt_gap": 0.5,
            "better": 10.0, "worse": 2.0, "equal": 3.0, "grid_charge_kwh_day": 0.3}  # fmt: skip


def _record(path: Path, name: str, cost: float, split: str = "val", **kw: object) -> dict:  # type: ignore[type-arg]
    return brain.record_run(strategy=name, split=split, n_days=91, start_soc=0.5, seeds=[None], metrics=_metrics(cost),
                            script="test", path=path, **kw)  # type: ignore[arg-type]  # fmt: skip


def test_record_run_appends_valid_json(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    _record(path, "A", 0.4)
    first = path.read_text()
    _record(path, "B", 0.3)
    assert path.read_text().startswith(first)  # append-only
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["strategy"] for r in rows] == ["A", "B"]
    for key in ("run_id", "timestamp", "git_commit", "git_dirty", "config_sha256", "metrics", "split", "n_days"):
        assert key in rows[0]
    assert [r["strategy"] for r in brain.best_runs("val", path)] == ["B", "A"]


def test_leaderboard_keeps_text_outside_markers(tmp_path: Path) -> None:
    runs, md = tmp_path / "runs.jsonl", tmp_path / "BRAIN.md"
    md.write_text(f"before\n{brain.MARK_START}\nold\n{brain.MARK_END}\nafter\n")
    _record(runs, "A", 0.4)
    brain.render_leaderboard(runs, md)
    text = md.read_text()
    assert text.startswith("before\n") and text.endswith("\nafter\n") and "old" not in text and "| A |" in text
    brain.render_leaderboard(runs, md)  # idempotent
    assert md.read_text() == text


def test_test_split_requires_final(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        _record(tmp_path / "runs.jsonl", "A", 0.4, split="test")
    assert _record(tmp_path / "runs.jsonl", "A", 0.4, split="test", final=True)["final"] is True
    env = FlexHomeEnv(data=load_hourly(sample=True), split="train", config=load_config())
    env.split = "test"  # type: ignore[assignment]
    with pytest.raises(PermissionError):
        evaluate_with_hours(IdlePolicy(load_config()), env)
    with pytest.raises(PermissionError):
        evaluate(IdlePolicy(load_config()), env=env)


def test_val_unseen_excludes_callback_days_sample() -> None:
    env = FlexHomeEnv(data=load_hourly(sample=True), split="train", config=load_config())
    seen, unseen = set(fixed_val_days(env, 5)), unseen_val_days(env, 5)
    assert len(unseen) == len(env.days) - 5 and not seen & set(unseen)


@pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="full processed data not available")
def test_val_unseen_has_61_days() -> None:
    env = FlexHomeEnv(split="val", config=load_config())
    unseen = unseen_val_days(env)
    assert len(env.days) == 91 and len(unseen) == 61 and not set(fixed_val_days(env)) & set(unseen)


def test_superseded_layer_b_design_is_hidden(tmp_path: Path) -> None:
    runs = tmp_path / "runs.jsonl"
    kw = {"n_days": 91, "start_soc": 0.5, "seeds": [None], "script": "test", "path": runs, "layer": "B"}
    brain.record_run(strategy="old", split="val", metrics=_metrics(0.1), design=None, **kw)  # type: ignore[arg-type]
    brain.record_run(strategy="new", split="val", metrics=_metrics(0.2), design=brain.LAYER_DESIGN["B"], **kw)  # type: ignore[arg-type]
    assert [r["strategy"] for r in brain.best_runs("val", runs, "B")] == ["new"]
    assert len(brain.load_runs(runs)) == 2  # nothing deleted
    assert "Superseded" in brain.leaderboard_text(runs)


def test_records_carry_tariff_version_and_old_tariff_is_hidden(tmp_path: Path) -> None:
    runs = tmp_path / "runs.jsonl"
    _record(runs, "new", 0.3)
    assert brain.load_runs(runs)[0]["tariff_version"] == brain.current_tariff() == "netzebw_2026_v2"
    # An old line (written before the field existed) stays in the file but counts as v1 and is hidden.
    old = {**brain.load_runs(runs)[0], "strategy": "old", "run_id": "x"}
    del old["tariff_version"]
    with runs.open("a", encoding="utf-8") as f:
        f.write(json.dumps(old) + "\n")
    assert [r["strategy"] for r in brain.best_runs("val", runs)] == ["new"]
    assert len(brain.load_runs(runs)) == 2  # append-only, nothing deleted
    assert "netzebw_2026_v1" in brain.leaderboard_text(runs)  # the hidden count is announced


def test_regap_rescales_old_layer_b_gaps_from_stored_costs() -> None:
    """Layer B records with the EV_Immediate gap are rescaled to (agent - LP) / (EV_SmartPV_dayplan - LP) on copies."""
    from flexpilot.brain import optimality_gap, regap

    def rec(cost: float, ref: str, seeds: list[float] | None = None) -> dict:
        rows = [{"seed": i, "cost_eur_day": c, "opt_gap": 9.9} for i, c in enumerate(seeds or [cost])]
        return {"metrics": {"cost_eur_day_mean": cost, "opt_gap": 9.9, "reference": ref, **({"opt_gap_std": 9.9} if seeds else {})},
                "per_seed": rows}  # fmt: skip

    best = {"LP optimum": rec(2.0, "EV_Immediate"), "EV_SmartPV_dayplan": rec(3.0, "EV_Immediate"),
            "agent": rec(2.5, "EV_Immediate", [2.4, 2.6])}  # fmt: skip
    out = regap(best, "B")
    assert out["LP optimum"]["metrics"]["opt_gap"] == 0.0 and out["EV_SmartPV_dayplan"]["metrics"]["opt_gap"] == 1.0
    assert out["agent"]["metrics"]["opt_gap"] == pytest.approx(0.5) == optimality_gap(2.5, 2.0, 3.0)
    assert out["agent"]["metrics"]["opt_gap_std"] == pytest.approx(0.141421356, rel=1e-6)  # std of 0.4 / 0.6
    assert out["agent"]["metrics"]["counts_reference"] == "EV_Immediate"
    assert best["agent"]["metrics"]["opt_gap"] == 9.9  # the input is untouched


def test_noise_level_runs_are_recorded_but_kept_off_the_leaderboard(tmp_path: Path) -> None:
    runs = tmp_path / "runs.jsonl"
    _record(runs, "official", 0.4)
    _record(runs, "official [noise 0.25]", 0.1, noise_level=0.25)
    rows = brain.load_runs(runs)
    assert "noise_level" not in rows[0] and rows[1]["noise_level"] == 0.25
    assert [r["strategy"] for r in brain.best_runs("val", runs)] == ["official"]
    assert len(rows) == 2  # append-only, nothing deleted
