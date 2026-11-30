"""Learning curves PPO vs DQN vs BC+PPO, one figure per layer, plus results/learning_curves.md.

Usage: uv run python scripts/plot_learning_curves.py
Evaluation only (no training, no brain records). Reads results/models/**/evaluations.npz.
"""

from __future__ import annotations

import pandas as pd

from flexpilot.analysis import learning_curves as lc
from flexpilot.data.loaders import PROJECT_ROOT

FIG_DIR = PROJECT_ROOT / "results" / "figures"
OUT = PROJECT_ROOT / "results" / "learning_curves.md"


def pm(x: pd.Series | list[float], fmt: str = ".3f") -> str:
    s = pd.Series(x, dtype=float)
    return f"{s.mean():{fmt}} ± {s.std(ddof=1):{fmt}}"


def main() -> None:
    curves = lc.load_curves()
    lines = ["# Learning curves: PPO vs DQN vs BC+PPO (tariff netzebw_2026_v2)", "",
             "Curves: SB3 EvalCallback on the 30 fixed callback days of the val split (mean ± std over 3 seeds). "
             "**Official results are the val_unseen61 values in the brain** (61 val days the callback never saw); "
             "the callback-day numbers are optimistic because the best checkpoint was picked on these days. "
             "Layer B curves are **unshielded** (the callback has no shield). BC+PPO: x = PPO fine-tuning steps, "
             "step 0 = BC-only policy (Layer B with shield).", ""]
    shield_tables: list[str] = []
    for layer, spec in lc.LAYERS.items():
        env = lc.make_env(layer)
        days = lc.callback_days(env)
        refs = lc.reference_costs(layer, env, days)
        bc = lc.bc_only_cost(layer, env, days)
        df = lc.add_bc_start(curves, layer, bc)
        agg = lc.aggregate(df)
        plain = lc.final_model_eval(layer, env, days, shield=False)
        finals = pd.concat([plain, lc.final_model_eval(layer, env, days, shield=True)]) if layer == "B" else None
        fig = lc.plot_learning_curves(agg, layer, refs, bc, finals, FIG_DIR / f"learning_curves_layer_{layer.lower()}")
        fig.clf()
        lines += [f"## Layer {layer}", "",
                  f"Callback days: {len(days)}. Strongest rule {spec.rule}: {refs['rule']:.3f} €/day, LP optimum: "
                  f"{refs['lp']:.3f} €/day, BC-only (step 0{', with shield' if layer == 'B' else ''}): {bc:.3f} €/day.", ""]
        head = "| Algorithm | Final (curve end), callback days €/day | First step below rule | val_unseen61 (brain) |"
        lines += [head, "|---|---|---|---|"]
        for algo_spec in spec.algos:
            a = algo_spec.label
            last = df[(df["layer"] == layer) & (df["algo"] == a)].sort_values("env_steps").groupby("seed").tail(1)
            step = lc.first_step_below(agg, layer, a, refs["rule"])
            first = "never" if step is None else ("0 (after BC)" if step == 0 else f"{step:,}")
            ub = lc.brain_val_unseen(layer, spec.brain_names_plain[a])
            ubs = lc.brain_val_unseen(layer, spec.brain_names[a]) if layer == "B" else None
            cell = f"{ub[0]:.3f} ± {ub[1]:.3f}" if ub else "n/a"
            if layer == "B":
                cell += f" (no shield) / {ubs[0]:.3f} ± {ubs[1]:.3f} (+Shield)" if ubs else ""
            lines.append(f"| {a} | {pm(last['cost_eur_per_day'])}{' (no shield)' if layer == 'B' else ''} | {first} | {cell} |")
        lines.append("")
        if finals is not None:
            shield_tables += ["## Shield effect on callback days (Layer B)", "",
                              "Final model (`final_model.zip`), same 30 callback days, mean ± std over 3 seeds. "
                              "Missed = departures below the EV target (mean over seeds, of the 30-day total).", "",
                              "| Algorithm | Final unshielded €/day | Final shielded €/day | Difference (shield - no shield) | "
                              "Missed departures (no shield → shield) |", "|---|---|---|---|---|"]
            for algo_spec in spec.algos:
                a = algo_spec.label
                u = finals[(finals["algo"] == a) & ~finals["shield"]].set_index("seed")
                s = finals[(finals["algo"] == a) & finals["shield"]].set_index("seed")
                dep = u["departures"].mean()
                shield_tables.append(
                    f"| {a} | {pm(u['cost_eur_per_day'])} | {pm(s['cost_eur_per_day'])} | "
                    f"{(s['cost_eur_per_day'] - u['cost_eur_per_day']).mean():+.3f} | "
                    f"{u['missed'].mean():.1f} → {s['missed'].mean():.1f} of {dep:.0f} |")
            shield_tables += ["", "Negative difference = the shield makes the policy cheaper (a missed departure costs about 0.79 €/kWh). "
                              "Official numbers: val_unseen61 values in the brain (see table above and BRAIN.md).", ""]
    OUT.write_text("\n".join(lines + shield_tables) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
