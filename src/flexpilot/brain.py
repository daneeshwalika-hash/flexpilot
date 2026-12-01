"""Project brain: append-only run registry (brain/runs.jsonl), leaderboard and lessons log.

``record_run`` appends one JSON line per evaluated agent / split; ``render_leaderboard`` rewrites
ONLY the text between the LEADERBOARD markers of brain/BRAIN.md; ``add_lesson`` appends a dated
entry to brain/lessons.md. Existing lines are never edited. Test-split results need ``final=True``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import statistics
import subprocess
import uuid
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from flexpilot.config import DEFAULT_CONFIG_PATH, _read_yaml
from flexpilot.data.loaders import PROJECT_ROOT

BRAIN_DIR = PROJECT_ROOT / "brain"
RUNS_PATH = BRAIN_DIR / "runs.jsonl"
BRAIN_MD = BRAIN_DIR / "BRAIN.md"
LESSONS_MD = BRAIN_DIR / "lessons.md"
MARK_START = "<!-- LEADERBOARD:START -->"
MARK_END = "<!-- LEADERBOARD:END -->"
SPLITS = ("train", "val", "val_unseen", "test")
LEADERBOARD_SPLITS = (("val", "val (91 days)"), ("val_unseen", "val_unseen (61 days, not used by the EvalCallback)"),
                      ("test", "test - FINAL"))  # fmt: skip
TZ = ZoneInfo("Europe/Berlin")
# Current evaluation design per layer. Records of a layer with another design (or none) are SUPERSEDED: they stay in
# runs.jsonl (append-only) but are hidden from the leaderboard. Layer B v2 = consistent EV start state.
LAYER_DESIGN: dict[str, str | None] = {"A": None, "B": "ev_start_v2"}
OLD_TARIFF = "netzebw_2026_v1"  # records written before the field existed (secondary-source §14a windows)


def current_tariff() -> str:
    """``tariff_version`` of the default config: the leaderboard and "current best" show only this tariff."""
    return str(_read_yaml(DEFAULT_CONFIG_PATH)["tariff_version"])


def require_final(split: str, final: bool) -> None:
    """The test split may only be evaluated with an explicit final flag (``--final``)."""
    if split == "test" and not final:
        raise PermissionError("The test split may only be evaluated once, with an explicit --final flag.")


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def git_state() -> tuple[str, bool]:
    """(HEAD commit, dirty?). Changes under brain/ do not count as dirty (they change on every run)."""
    return _git("rev-parse", "--short", "HEAD") or "unknown", bool(_git("status", "--porcelain", "--", ".", ":!brain"))


def config_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_run(
    *,
    strategy: str,
    split: str,
    n_days: int,
    start_soc: float,
    seeds: list[int | None],
    metrics: dict[str, float],
    per_seed: list[dict[str, Any]] | None = None,
    script: str,
    config_path: Path | None = None,
    model_path: str | list[str] | None = None,
    mlflow_run_id: str | None = None,
    note: str = "",
    final: bool = False,
    path: Path = RUNS_PATH,
    layer: str = "A",
    design: str | None = None,
    tariff_version: str | None = None,
    noise_level: float | None = None,
) -> dict[str, Any]:
    """Append one run to the registry and return the record. Never rewrites earlier lines."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    require_final(split, final)
    commit, dirty = git_state()
    cfg_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    record: dict[str, Any] = {
        "run_id": uuid.uuid4().hex[:10],
        "timestamp": dt.datetime.now(TZ).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "script": script,
        "config_path": str(cfg_path.relative_to(PROJECT_ROOT)) if cfg_path.is_relative_to(PROJECT_ROOT) else str(cfg_path),
        "config_sha256": config_sha256(cfg_path) if cfg_path.exists() else "",
        "layer": layer,
        "design": design,
        "tariff_version": tariff_version or current_tariff(),
        "strategy": strategy,
        "split": split,
        "final": bool(final and split == "test"),
        "n_days": n_days,
        "start_soc": start_soc,
        "seeds": seeds,
        "metrics": metrics,
        "per_seed": per_seed or [],
        "model_path": model_path,
        "mlflow_run_id": mlflow_run_id,
        "note": note,
    }
    if noise_level is not None:  # forecast-noise robustness runs: kept out of the leaderboard (see best_runs)
        record["noise_level"] = float(noise_level)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_runs(path: Path = RUNS_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def best_runs(split: str, path: Path = RUNS_PATH, layer: str = "A") -> list[dict[str, Any]]:
    """Per strategy the run with the lowest mean cost on ``split`` (of one layer), cheapest first.

    Records written before layers existed count as layer A; records without ``tariff_version`` count as
    ``OLD_TARIFF`` and are hidden (only the current tariff is shown).
    """
    best: dict[str, dict[str, Any]] = {}
    tariff = current_tariff()
    for r in load_runs(path):
        if r.get("tariff_version", OLD_TARIFF) != tariff:
            continue
        if r["split"] != split or r.get("layer", "A") != layer or (split == "test" and not r.get("final")):
            continue
        if "noise_level" in r:  # robustness study with perturbed forecasts, not an official result
            continue
        if r.get("design") != LAYER_DESIGN.get(layer):  # superseded design (e.g. Layer B with the fixed EV start 0.5)
            continue
        cur = best.get(r["strategy"])
        if cur is None or r["metrics"]["cost_eur_day_mean"] < cur["metrics"]["cost_eur_day_mean"]:
            best[r["strategy"]] = r
    return sorted(regap(best, layer).values(), key=lambda r: r["metrics"]["cost_eur_day_mean"])


STRONGEST_RULE = {"A": "SelfConsumption", "B": "EV_SmartPV_dayplan"}  # optimality gap 1.00 by definition
LP_STRATEGY = "LP optimum"


def optimality_gap(cost: float, lp_cost: float, rule_cost: float) -> float:
    """(agent - LP) / (strongest rule - LP): the LP has gap 0.0, the strongest rule exactly 1.0."""
    return (cost - lp_cost) / (rule_cost - lp_cost)


def regap(best: dict[str, dict[str, Any]], layer: str) -> dict[str, dict[str, Any]]:
    """Rescale records whose gap refers to another reference (Layer B before 2026-11-27: EV_Immediate).

    Works on copies, from the stored costs only (runs.jsonl is never changed): gap = optimality_gap(cost, LP, strongest rule)
    of the same split; per-seed gaps and ``opt_gap_std`` follow. The paired better/worse/equal counts cannot be rescaled
    (they need the daily costs); they keep their stored reference, named in ``metrics["counts_reference"]``.
    """
    rule, lp = best.get(STRONGEST_RULE[layer]), best.get(LP_STRATEGY)
    if rule is None or lp is None:
        return best
    out: dict[str, dict[str, Any]] = {}
    for name, r in best.items():
        m = r["metrics"]
        stored = m.get("reference", STRONGEST_RULE[layer])
        if stored == STRONGEST_RULE[layer]:
            out[name] = r
            continue
        lp_c, rule_c = lp["metrics"]["cost_eur_day_mean"], rule["metrics"]["cost_eur_day_mean"]
        rows = [{**row, "opt_gap": optimality_gap(row["cost_eur_day"], lp_c, rule_c)} for row in r["per_seed"]]
        m2 = {**m, "opt_gap": optimality_gap(m["cost_eur_day_mean"], lp_c, rule_c), "reference": STRONGEST_RULE[layer],
              "counts_reference": stored}  # fmt: skip
        if "opt_gap_std" in m:
            m2["opt_gap_std"] = statistics.stdev(row["opt_gap"] for row in rows)
        out[name] = {**r, "metrics": m2, "per_seed": rows}
    return out


def _row(r: dict[str, Any]) -> str:
    m = r["metrics"]
    seeds = len([s for s in r["seeds"] if s is not None]) or 1
    kind = "seeds" if seeds > 1 else "days"
    cost = f"{m['cost_eur_day_mean']:.3f} ± {m['cost_eur_day_std']:.3f} ({kind})"
    gap = f"{m['opt_gap']:.2f}" + (f" ± {m['opt_gap_std']:.2f}" if seeds > 1 and "opt_gap_std" in m else "")
    grid = f"{m['grid_charge_kwh_day']:.2f}" + (
        f" ± {m['grid_charge_kwh_day_std']:.2f}" if seeds > 1 and "grid_charge_kwh_day_std" in m else ""
    )
    bwe = f"{m['better']:.1f}/{m['worse']:.1f}/{m['equal']:.1f}" if seeds > 1 else f"{m['better']:.0f}/{m['worse']:.0f}/{m['equal']:.0f}"
    dirty = "+dirty" if r["git_dirty"] else ""
    return f"| {r['strategy']} | {cost} | {seeds} | {gap} | {bwe} | {grid} | {r['timestamp'][:10]} | {r['git_commit']}{dirty} |"


def _row_b(r: dict[str, Any]) -> str:
    """Layer B row: the Layer A cells plus EV charge and shortfall (kWh/day)."""
    m = r["metrics"]
    base = _row(r).rsplit(" | ", 2)  # [... | grid, date, commit |]
    extra = f"{m.get('ev_charge_kwh_day', float('nan')):.1f} | {m.get('ev_shortfall_kwh_day', float('nan')):.2f}"
    return f"{base[0]} | {extra} | {base[1]} | {base[2]}"


def leaderboard_text(path: Path = RUNS_PATH) -> str:
    parts: list[str] = []
    for layer, layer_title in (("A", "Layer A (battery)"), ("B", "Layer B (battery + EV)")):
        for split, title in LEADERBOARD_SPLITS:
            runs = best_runs(split, path, layer)
            if not runs:
                continue
            ref = "EV_Immediate (older records) / EV_SmartPV_dayplan" if layer == "B" else "SC"
            head = f"| Strategy | Net cost €/day | Seeds | Opt. gap (SC=1) | Better/worse/equal vs {ref} | Grid kWh/day |"
            if layer == "B":
                head = head.replace("(SC=1)", "(EV_SmartPV_dayplan=1)")
            head += " EV kWh/day | EV shortfall kWh/day | Date | Commit |" if layer == "B" else " Date | Commit |"
            rows = [(_row_b if layer == "B" else _row)(r) for r in runs]
            parts += [f"**{layer_title} - {title}** - best run per strategy (€/day net cost; ± over seeds if several "
                      "seeds, else over days)", "", head, "|" + "---|" * (head.count("|") - 1), *rows, ""]  # fmt: skip
    tariff = current_tariff()
    runs = [r for r in load_runs(path) if r.get("tariff_version", OLD_TARIFF) == tariff]
    old = {(r["layer"], r["strategy"], r["split"]) for r in runs
           if r.get("layer", "A") != "A" and r.get("design") != LAYER_DESIGN.get(r.get("layer", "A"))}  # fmt: skip
    n_old = len({(r.get("layer", "A"), r["strategy"], r["split"]) for r in load_runs(path)
                 if r.get("tariff_version", OLD_TARIFF) != tariff})  # fmt: skip
    if n_old:
        parts += [f"_Tariff {tariff}: {n_old} strategy/split results of earlier tariff versions "
                  f"({OLD_TARIFF}, secondary-source §14a windows) are hidden; they remain in runs.jsonl._", ""]
    if old:
        parts += [f"_Superseded and hidden: {len(old)} Layer B strategy/split results of the old design (fixed EV start "
                  "SoC 0.5, before 'consistent EV start v2'); they remain in runs.jsonl._", ""]
    return "\n".join(parts).rstrip() + "\n" if parts else "_no runs yet_\n"


def render_leaderboard(runs_path: Path = RUNS_PATH, md_path: Path = BRAIN_MD) -> None:
    """Rewrite only the text between the LEADERBOARD markers of ``md_path``."""
    text = md_path.read_text(encoding="utf-8")
    if MARK_START not in text or MARK_END not in text:
        raise ValueError(f"{md_path} has no {MARK_START} / {MARK_END} markers")
    head, rest = text.split(MARK_START, 1)
    _, tail = rest.split(MARK_END, 1)
    md_path.write_text(f"{head}{MARK_START}\n{leaderboard_text(runs_path)}{MARK_END}{tail}", encoding="utf-8")


def add_lesson(
    hypothesis: str,
    experiment: str,
    result: str,
    conclusion: str,
    next_action: str,
    *,
    date: str | None = None,
    path: Path = LESSONS_MD,
) -> None:
    """Append a dated entry to lessons.md (append-only)."""
    date = date or dt.datetime.now(TZ).date().isoformat()
    block = (f"\n## {date} · {hypothesis}\n- **Hypothesis:** {hypothesis}\n- **Experiment:** {experiment}\n"
             f"- **Result:** {result}\n- **Conclusion:** {conclusion}\n- **Next action:** {next_action}\n")  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("# Lessons (append-only)\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as f:
        f.write(block)
