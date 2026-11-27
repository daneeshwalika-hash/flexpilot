# FlexPilot brain

Persistent memory of all results and lessons. Read this file and the last 10 entries of
[lessons.md](lessons.md) at the start of every task. Runs live in [runs.jsonl](runs.jsonl)
(append-only, never edit existing lines). CLI: `uv run python scripts/brain.py show|rebuild|add-lesson`.

## Leaderboard (auto)

<!-- LEADERBOARD:START -->
**Layer A (battery) - val (91 days)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap | Better/worse/equal vs SC | Grid kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|
| LP optimum | 0.277 ± 1.352 (days) | 1 | 0.00 | 75/0/16 | 0.95 | 2026-11-26 | 40f10b8+dirty |
| Mode expert (LP -> modes) | 0.320 ± 1.357 (days) | 1 | 0.24 | 65/12/14 | 1.07 | 2026-11-26 | 40f10b8+dirty |
| BC+PPO (150 ep) | 0.370 ± 0.012 (seeds) | 3 | 0.53 ± 0.07 | 57.7/14.0/19.3 | 0.55 ± 0.05 | 2026-11-26 | 319dcc0+dirty |
| BC+PPO (30 ep) | 0.377 ± 0.012 (seeds) | 3 | 0.57 ± 0.07 | 67.0/4.3/19.7 | 0.31 ± 0.16 | 2026-11-26 | 40f10b8+dirty |
| BC-only (150 ep) | 0.403 ± 1.426 (days) | 1 | 0.71 | 54/24/13 | 0.69 | 2026-11-26 | 319dcc0+dirty |
| BC-only (30 ep) | 0.405 ± 1.457 (days) | 1 | 0.72 | 67/8/16 | 0.44 | 2026-11-26 | 40f10b8+dirty |
| DQN 500k | 0.428 ± 0.003 (seeds) | 3 | 0.86 ± 0.02 | 46.0/36.0/9.0 | 0.14 ± 0.24 | 2026-11-27 | 5fc279b+dirty |
| PPO 500k ent_coef=0.01 | 0.449 ± 0.011 (seeds) | 3 | 0.97 ± 0.06 | 18.3/28.0/44.7 | 0.00 ± 0.00 | 2026-11-26 | 40f10b8+dirty |
| PPO 500k ent_coef=0 | 0.450 ± 0.009 (seeds) | 3 | 0.98 ± 0.05 | 16.0/28.3/46.7 | 0.00 ± 0.00 | 2026-11-26 | 40f10b8+dirty |
| SelfConsumption | 0.454 ± 1.546 (days) | 1 | 1.00 | 0/0/91 | 0.00 | 2026-11-26 | 40f10b8+dirty |
| PPO (seed 42, 500k steps) | 0.461 ± 1.494 (days) | 1 | 1.04 | 16/43/32 | 0.00 | 2026-11-26 | e60e964+dirty |
| Q-learning (tabular) | 0.704 ± 0.126 (seeds) | 3 | 2.41 ± 0.71 | 18.7/71.3/1.0 | 0.69 ± 0.28 | 2026-11-26 | 40f10b8+dirty |
| PriceThreshold | 1.188 ± 1.172 (days) | 1 | 5.15 | 15/76/0 | 5.60 | 2026-11-26 | 40f10b8+dirty |
| Idle (no battery) | 1.567 ± 1.147 (days) | 1 | 7.28 | 8/83/0 | 0.00 | 2026-11-26 | 40f10b8+dirty |

**Layer A (battery) - val_unseen (61 days, not used by the EvalCallback)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap | Better/worse/equal vs SC | Grid kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|
| LP optimum | 0.299 ± 1.471 (days) | 1 | 0.00 | 50/0/11 | 1.07 | 2026-11-26 | 40f10b8+dirty |
| Mode expert (LP -> modes) | 0.342 ± 1.473 (days) | 1 | 0.22 | 45/8/8 | 1.17 | 2026-11-26 | 40f10b8+dirty |
| BC+PPO (150 ep) | 0.406 ± 0.014 (seeds) | 3 | 0.56 ± 0.07 | 39.0/10.0/12.0 | 0.67 ± 0.05 | 2026-11-26 | 319dcc0+dirty |
| BC+PPO (30 ep) | 0.410 ± 0.013 (seeds) | 3 | 0.57 ± 0.07 | 46.0/3.3/11.7 | 0.36 ± 0.19 | 2026-11-26 | 40f10b8+dirty |
| BC-only (30 ep) | 0.438 ± 1.580 (days) | 1 | 0.72 | 47/5/9 | 0.49 | 2026-11-26 | 40f10b8+dirty |
| BC-only (150 ep) | 0.438 ± 1.555 (days) | 1 | 0.72 | 37/17/7 | 0.85 | 2026-11-26 | 319dcc0+dirty |
| DQN 500k | 0.463 ± 0.007 (seeds) | 3 | 0.85 ± 0.04 | 31.7/23.7/5.7 | 0.14 ± 0.24 | 2026-11-27 | 5fc279b+dirty |
| PPO 500k ent_coef=0.01 | 0.487 ± 0.011 (seeds) | 3 | 0.98 ± 0.06 | 12.3/19.0/29.7 | 0.00 ± 0.00 | 2026-11-26 | 40f10b8+dirty |
| PPO 500k ent_coef=0 | 0.489 ± 0.008 (seeds) | 3 | 0.99 ± 0.04 | 10.7/19.3/31.0 | 0.00 ± 0.00 | 2026-11-26 | 40f10b8+dirty |
| SelfConsumption | 0.492 ± 1.669 (days) | 1 | 1.00 | 0/0/61 | 0.00 | 2026-11-26 | 40f10b8+dirty |
| PPO (seed 42, 500k steps) | 0.499 ± 1.620 (days) | 1 | 1.04 | 12/30/19 | 0.00 | 2026-11-26 | e60e964+dirty |
| Q-learning (tabular) | 0.736 ± 0.138 (seeds) | 3 | 2.27 ± 0.72 | 12.3/47.7/1.0 | 0.80 ± 0.41 | 2026-11-26 | 40f10b8+dirty |
| PriceThreshold | 1.220 ± 1.260 (days) | 1 | 4.79 | 12/49/0 | 5.64 | 2026-11-26 | 40f10b8+dirty |
| Idle (no battery) | 1.565 ± 1.205 (days) | 1 | 6.59 | 8/53/0 | 0.00 | 2026-11-26 | 40f10b8+dirty |

**Layer B (battery + EV) - val (91 days)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap | Better/worse/equal vs EV_Immediate | Grid kWh/day | EV kWh/day | EV shortfall kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|---|---|
| LP optimum | 1.792 ± 2.192 (days) | 1 | 0.00 | 91/0/0 | 0.98 | 10.0 | 0.00 | 2026-11-26 | af7d610+dirty |
| LP_no_batt_grid | 1.846 ± 2.273 (days) | 1 | 0.02 | 91/0/0 | 0.00 | 10.1 | 0.00 | 2026-11-26 | af7d610+dirty |
| Mode expert (LP -> modes) | 1.971 ± 2.261 (days) | 1 | 0.07 | 89/1/1 | 1.14 | 11.1 | 0.11 | 2026-11-26 | 8364d2f+dirty |
| BC+PPO (Layer B) | 2.010 ± 0.035 (seeds) | 3 | 0.08 ± 0.01 | 90.0/1.0/0.0 | 0.29 ± 0.07 | 11.9 | 0.07 | 2026-11-26 | 8364d2f+dirty |
| Mode expert (LP -> modes)+Shield | 2.026 ± 2.278 (days) | 1 | 0.09 | 87/3/1 | 1.14 | 12.6 | 0.00 | 2026-11-26 | 53894b8+dirty |
| BC+PPO (Layer B)+Shield | 2.051 ± 0.038 (seeds) | 3 | 0.10 ± 0.01 | 87.3/3.7/0.0 | 0.25 ± 0.04 | 12.8 | 0.00 | 2026-11-26 | 53894b8+dirty |
| PPO 500k (Layer B)+Shield | 2.103 ± 0.028 (seeds) | 3 | 0.12 ± 0.01 | 91.0/0.0/0.0 | 0.00 ± 0.01 | 18.6 | 0.00 | 2026-11-26 | 53894b8+dirty |
| PPO 500k (Layer B) | 2.110 ± 0.030 (seeds) | 3 | 0.12 ± 0.01 | 90.7/0.3/0.0 | 0.00 ± 0.01 | 18.6 | 0.01 | 2026-11-26 | 8364d2f+dirty |
| EV_SmartPV_dayplan | 2.134 ± 2.442 (days) | 1 | 0.13 | 90/0/1 | 0.00 | 11.2 | 0.00 | 2026-11-26 | a7025df+dirty |
| BC-only (Layer B)+Shield | 2.173 ± 2.409 (days) | 1 | 0.15 | 85/6/0 | 0.84 | 12.3 | 0.00 | 2026-11-26 | 53894b8+dirty |
| BC-only (Layer B) | 2.240 ± 2.582 (days) | 1 | 0.17 | 84/7/0 | 0.89 | 10.3 | 0.30 | 2026-11-26 | 8364d2f+dirty |
| EV_SmartCheapest | 2.311 ± 2.154 (days) | 1 | 0.20 | 86/1/4 | 0.00 | 10.2 | 0.00 | 2026-11-26 | af7d610+dirty |
| DQN 500k (Layer B)+Shield | 2.343 ± 0.076 (seeds) | 3 | 0.21 ± 0.03 | 87.7/3.3/0.0 | 0.14 ± 0.23 | 16.9 | 0.00 | 2026-11-27 | 5fc279b+dirty |
| EV_SmartPV | 2.738 ± 2.503 (days) | 1 | 0.36 | 89/1/1 | 0.00 | 20.9 | 0.00 | 2026-11-26 | a7025df+dirty |
| DQN 500k (Layer B) | 2.776 ± 0.080 (seeds) | 3 | 0.38 ± 0.03 | 81.3/9.7/0.0 | 0.15 ± 0.24 | 15.8 | 0.61 | 2026-11-27 | 5fc279b+dirty |
| EV_PVFirst | 3.063 ± 2.772 (days) | 1 | 0.49 | 81/10/0 | 0.00 | 11.4 | 0.00 | 2026-11-26 | af7d610+dirty |
| EV_Immediate | 4.402 ± 2.676 (days) | 1 | 1.00 | 0/0/91 | 0.00 | 20.1 | 0.00 | 2026-11-26 | af7d610+dirty |
| Idle (EV_Immediate, no battery) | 5.514 ± 2.462 (days) | 1 | 1.43 | 8/83/0 | 0.00 | 20.1 | 0.00 | 2026-11-26 | af7d610+dirty |

**Layer B (battery + EV) - val_unseen (61 days, not used by the EvalCallback)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap | Better/worse/equal vs EV_Immediate | Grid kWh/day | EV kWh/day | EV shortfall kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|---|---|
| LP optimum | 1.886 ± 2.290 (days) | 1 | 0.00 | 61/0/0 | 1.09 | 10.3 | 0.00 | 2026-11-26 | af7d610+dirty |
| LP_no_batt_grid | 1.946 ± 2.375 (days) | 1 | 0.02 | 61/0/0 | 0.00 | 10.3 | 0.00 | 2026-11-26 | af7d610+dirty |
| Mode expert (LP -> modes) | 2.070 ± 2.336 (days) | 1 | 0.07 | 60/0/1 | 1.26 | 11.4 | 0.10 | 2026-11-26 | 8364d2f+dirty |
| Mode expert (LP -> modes)+Shield | 2.109 ± 2.357 (days) | 1 | 0.08 | 60/0/1 | 1.26 | 12.7 | 0.00 | 2026-11-26 | 53894b8+dirty |
| BC+PPO (Layer B) | 2.134 ± 0.052 (seeds) | 3 | 0.09 ± 0.02 | 60.0/1.0/0.0 | 0.30 ± 0.13 | 12.1 | 0.09 | 2026-11-26 | 8364d2f+dirty |
| BC+PPO (Layer B)+Shield | 2.144 ± 0.039 (seeds) | 3 | 0.09 ± 0.01 | 60.3/0.7/0.0 | 0.24 ± 0.09 | 13.0 | 0.00 | 2026-11-26 | 53894b8+dirty |
| BC-only (Layer B)+Shield | 2.243 ± 2.471 (days) | 1 | 0.13 | 60/1/0 | 0.92 | 12.3 | 0.00 | 2026-11-26 | 53894b8+dirty |
| PPO 500k (Layer B)+Shield | 2.249 ± 0.037 (seeds) | 3 | 0.13 ± 0.01 | 61.0/0.0/0.0 | 0.00 ± 0.00 | 18.6 | 0.00 | 2026-11-26 | 53894b8+dirty |
| PPO 500k (Layer B) | 2.259 ± 0.045 (seeds) | 3 | 0.13 ± 0.02 | 60.7/0.3/0.0 | 0.00 ± 0.00 | 18.6 | 0.02 | 2026-11-26 | 8364d2f+dirty |
| EV_SmartPV_dayplan | 2.275 ± 2.560 (days) | 1 | 0.14 | 61/0/0 | 0.00 | 11.0 | 0.00 | 2026-11-26 | a7025df+dirty |
| BC-only (Layer B) | 2.305 ± 2.607 (days) | 1 | 0.15 | 58/3/0 | 1.00 | 10.6 | 0.26 | 2026-11-26 | 8364d2f+dirty |
| EV_SmartCheapest | 2.459 ± 2.249 (days) | 1 | 0.21 | 58/1/2 | 0.00 | 9.9 | 0.00 | 2026-11-26 | af7d610+dirty |
| DQN 500k (Layer B)+Shield | 2.495 ± 0.098 (seeds) | 3 | 0.22 ± 0.04 | 58.0/3.0/0.0 | 0.13 ± 0.21 | 17.3 | 0.00 | 2026-11-27 | 5fc279b+dirty |
| EV_SmartPV | 2.938 ± 2.610 (days) | 1 | 0.38 | 60/1/0 | 0.00 | 21.6 | 0.00 | 2026-11-26 | a7025df+dirty |
| DQN 500k (Layer B) | 2.982 ± 0.113 (seeds) | 3 | 0.39 ± 0.04 | 54.3/6.7/0.0 | 0.14 ± 0.22 | 16.2 | 0.68 | 2026-11-27 | 5fc279b+dirty |
| EV_PVFirst | 3.173 ± 2.797 (days) | 1 | 0.46 | 58/3/0 | 0.00 | 11.2 | 0.00 | 2026-11-26 | af7d610+dirty |
| EV_Immediate | 4.662 ± 2.643 (days) | 1 | 1.00 | 0/0/61 | 0.00 | 20.7 | 0.00 | 2026-11-26 | af7d610+dirty |
| Idle (EV_Immediate, no battery) | 5.733 ± 2.356 (days) | 1 | 1.39 | 8/53/0 | 0.00 | 20.7 | 0.00 | 2026-11-26 | af7d610+dirty |

_Superseded and hidden: 10 Layer B strategy/split results of the old design (fixed EV start SoC 0.5, before 'consistent EV start v2'); they remain in runs.jsonl._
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
