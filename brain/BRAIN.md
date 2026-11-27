# FlexPilot brain

Persistent memory of all results and lessons. Read this file and the last 10 entries of
[lessons.md](lessons.md) at the start of every task. Runs live in [runs.jsonl](runs.jsonl)
(append-only, never edit existing lines). CLI: `uv run python scripts/brain.py show|rebuild|add-lesson`.

## Leaderboard (auto)

<!-- LEADERBOARD:START -->
**Layer A (battery) - val (91 days)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap | Better/worse/equal vs SC | Grid kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|
| LP optimum | 0.283 ± 1.367 (days) | 1 | 0.00 | 72/0/19 | 0.77 | 2026-11-27 | 35459f6+dirty |
| SelfConsumption | 0.423 ± 1.508 (days) | 1 | 1.00 | 0/0/91 | 0.00 | 2026-11-27 | 35459f6+dirty |
| PriceThreshold | 0.779 ± 1.404 (days) | 1 | 3.53 | 8/57/26 | 3.42 | 2026-11-27 | 35459f6+dirty |
| Idle (no battery) | 1.540 ± 1.117 (days) | 1 | 8.96 | 8/83/0 | 0.00 | 2026-11-27 | 35459f6+dirty |

**Layer A (battery) - val_unseen (61 days, not used by the EvalCallback)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap | Better/worse/equal vs SC | Grid kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|
| LP optimum | 0.302 ± 1.480 (days) | 1 | 0.00 | 48/0/13 | 0.92 | 2026-11-27 | 35459f6+dirty |
| SelfConsumption | 0.458 ± 1.625 (days) | 1 | 1.00 | 0/0/61 | 0.00 | 2026-11-27 | 35459f6+dirty |
| PriceThreshold | 0.770 ± 1.518 (days) | 1 | 3.00 | 7/35/19 | 3.32 | 2026-11-27 | 35459f6+dirty |
| Idle (no battery) | 1.534 ± 1.169 (days) | 1 | 7.90 | 8/53/0 | 0.00 | 2026-11-27 | 35459f6+dirty |

**Layer B (battery + EV) - val (91 days)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap | Better/worse/equal vs EV_Immediate | Grid kWh/day | EV kWh/day | EV shortfall kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|---|---|
| LP optimum | 2.162 ± 2.240 (days) | 1 | 0.00 | 91/0/0 | 0.85 | 10.3 | 0.00 | 2026-11-27 | 35459f6+dirty |
| LP_no_batt_grid | 2.193 ± 2.287 (days) | 1 | 0.02 | 91/0/0 | 0.00 | 10.4 | 0.00 | 2026-11-27 | 35459f6+dirty |
| Mode expert (LP -> modes) | 2.459 ± 2.467 (days) | 1 | 0.15 | 85/5/1 | 1.12 | 11.4 | 0.21 | 2026-11-27 | 35459f6+dirty |
| EV_SmartPV_dayplan | 2.500 ± 2.385 (days) | 1 | 0.17 | 90/0/1 | 0.00 | 11.2 | 0.00 | 2026-11-27 | 35459f6+dirty |
| EV_SmartCheapest | 2.652 ± 2.128 (days) | 1 | 0.25 | 86/1/4 | 0.00 | 10.2 | 0.00 | 2026-11-27 | 35459f6+dirty |
| EV_PVFirst | 2.759 ± 2.527 (days) | 1 | 0.31 | 83/8/0 | 0.00 | 11.4 | 0.00 | 2026-11-27 | 35459f6+dirty |
| EV_SmartPV | 2.866 ± 2.426 (days) | 1 | 0.36 | 89/1/1 | 0.00 | 20.5 | 0.00 | 2026-11-27 | 35459f6+dirty |
| EV_Immediate | 4.109 ± 2.491 (days) | 1 | 1.00 | 0/0/91 | 0.00 | 20.1 | 0.00 | 2026-11-27 | 35459f6+dirty |
| Idle (EV_Immediate, no battery) | 5.224 ± 2.278 (days) | 1 | 1.57 | 8/83/0 | 0.00 | 20.1 | 0.00 | 2026-11-27 | 35459f6+dirty |

**Layer B (battery + EV) - val_unseen (61 days, not used by the EvalCallback)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap | Better/worse/equal vs EV_Immediate | Grid kWh/day | EV kWh/day | EV shortfall kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|---|---|
| LP optimum | 2.268 ± 2.310 (days) | 1 | 0.00 | 61/0/0 | 0.98 | 10.5 | 0.00 | 2026-11-27 | 35459f6+dirty |
| LP_no_batt_grid | 2.302 ± 2.358 (days) | 1 | 0.02 | 61/0/0 | 0.00 | 10.3 | 0.00 | 2026-11-27 | 35459f6+dirty |
| Mode expert (LP -> modes) | 2.577 ± 2.531 (days) | 1 | 0.15 | 58/2/1 | 1.25 | 11.6 | 0.21 | 2026-11-27 | 35459f6+dirty |
| EV_SmartPV_dayplan | 2.651 ± 2.459 (days) | 1 | 0.19 | 61/0/0 | 0.00 | 11.0 | 0.00 | 2026-11-27 | 35459f6+dirty |
| EV_SmartCheapest | 2.806 ± 2.190 (days) | 1 | 0.26 | 58/1/2 | 0.00 | 9.9 | 0.00 | 2026-11-27 | 35459f6+dirty |
| EV_PVFirst | 2.888 ± 2.547 (days) | 1 | 0.30 | 60/1/0 | 0.00 | 11.2 | 0.00 | 2026-11-27 | 35459f6+dirty |
| EV_SmartPV | 3.064 ± 2.485 (days) | 1 | 0.39 | 60/1/0 | 0.00 | 21.3 | 0.00 | 2026-11-27 | 35459f6+dirty |
| EV_Immediate | 4.332 ± 2.471 (days) | 1 | 1.00 | 0/0/61 | 0.00 | 20.7 | 0.00 | 2026-11-27 | 35459f6+dirty |
| Idle (EV_Immediate, no battery) | 5.406 ± 2.178 (days) | 1 | 1.52 | 8/53/0 | 0.00 | 20.7 | 0.00 | 2026-11-27 | 35459f6+dirty |

_Tariff netzebw_2026_v2: 64 strategy/split results of earlier tariff versions (netzebw_2026_v1, secondary-source §14a windows) are hidden; they remain in runs.jsonl._
<!-- LEADERBOARD:END -->

## Current best per layer

- **Layer A (battery): CURRENT BEST = BC+PPO (150 ep)** - LP mode expert -> behaviour cloning 150 epochs (holdout acc 0.896) -> PPO 300k steps (lr 1e-4, clip 0.1, ent_coef 0), 3 seeds. val_unseen61 0.406 ± 0.014 €/day (SelfConsumption 0.492, LP 0.299), val91 0.370 ± 0.012, grid charging 0.55 kWh/day. Chosen by val_unseen; the margin over BC+PPO (30 ep) (0.410 ± 0.013) is within seed noise. Config configs/bc_ppo_e150.yaml, models results/models/bc_ppo_e150/. No further BC tuning planned.
- **Layer B (battery + EV): CURRENT BEST — Layer B = BC+PPO+Shield** (the EV safety shield, `flexpilot.agents.shield`, forces FAST when the departure target would no longer be reachable; no retraining; val_unseen61 2.144 ± 0.039 €/day, 0 of 54 departures missed, 0.08 overrides/day, cost of safety +0.010 €/day vs unshielded 2.134; best rule 2.275). Underlying agent: **BC+PPO (Layer B)** - LP mode expert (15 actions) -> BC (150 epochs, joint holdout acc 0.841) -> PPO 300k (lr 1e-4, clip 0.1, ent_coef 0), 3 seeds: val_unseen61 2.134 ± 0.052 €/day (best rule 2.275, plain PPO 2.259 ± 0.045, LP 1.886), val91 2.010 ± 0.035; 36 % of the rule-to-LP gap; EV shortfall 0.09 kWh/day (about 9 % of departures below target), battery grid charging 0.30 kWh/day (LP 1.09). Configs configs/bc_ppo_layer_b.yaml, models results/models/bc_ppo_layer_b/, table results/layer_b_rl.md. Baselines (design "consistent EV start v2", rules v3) (design "consistent EV start v2", rules v3). Baseline to beat = **EV_SmartPV_dayplan** (PV_ONLY at >= 1.4 kW surplus, else cheapest hours before the departure; val91 2.134, val_unseen61 2.275 €/day); EV_SmartPV as specified (evening plan) is worse (2.938) and EV_SmartCheapest ignored PV (2.459). LP upper bound 1.792 / 1.886. Headroom vs the best rule 0.343 / 0.389 €/day (125 / 142 €/year): battery arbitrage 0.055 / 0.060, EV / coordination 0.288 / 0.329. Gate (>= 0.10 €/day on val_unseen61) passed. Checks: energy balance exact; SoC rise <= one FAST hour for the price-aware strategies. Config configs/household_layer_b.yaml, `scripts/evaluate_layer_b.py`.
- Layer C (+ heat pump): not started.

## Open hypotheses

- Fine-tuning drifts away from rare grid-charging because of noisy advantages (long-horizon credit assignment); a BC/KL regulariser (penalty for leaving the BC policy) could keep it.

- Layer B: BC+PPO took 0.14 €/day of the 0.39 €/day headroom over EV_SmartPV_dayplan on val_unseen61. The rest is still open: fine-tuning drifts away from battery grid charging (as in Layer A) and the agent misses the EV target on ~9 % of departures; a BC/KL regulariser or reward shaping might keep both.

## Rejected hypotheses

- Q-learning fails because of unvisited actions (only 1 of 2184 decisions affected; real cause was the non-Markov reward, fixed with delta_soc in the observation).
- PPO grid-charges if it sees full-day prices (obs47: no change, PPO ties SelfConsumption).
- ent_coef 0.01 fixes PPO exploration (0.449 ± 0.011 vs 0.450 ± 0.009, no difference).
- Q-learning (480 states) can beat SelfConsumption (closed).

## Working rules

- Run trainings sequentially, never two in parallel (parallel was slower).
- At least 3 seeds for every claim; report mean ± std over seeds.
- Select models by val_unseen (61 days), not val91: the EvalCallback checkpoint was picked on 30 of the 91 val days.
- The test split is touched once, at the very end, with `--final`.
- Run `fprestart` after changes to env/, configs/, prices or app/ (Streamlit keeps old code).
- Never repeat a rejected experiment without saying so.
