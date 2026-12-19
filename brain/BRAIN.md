# FlexPilot brain

Persistent memory of all results and lessons. Read this file and the last 10 entries of
[lessons.md](lessons.md) at the start of every task. Runs live in [runs.jsonl](runs.jsonl)
(append-only, never edit existing lines). CLI: `uv run python scripts/brain.py show|rebuild|add-lesson`.

## Leaderboard (auto)

<!-- LEADERBOARD:START -->
**Layer A (battery) - val (91 days)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap (SC=1) | Better/worse/equal vs SC | Grid kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|
| LP optimum | 0.283 ± 1.367 (days) | 1 | 0.00 | 72/0/19 | 0.77 | 2026-11-27 | 35459f6+dirty |
| Mode expert (LP -> modes) | 0.317 ± 1.377 (days) | 1 | 0.24 | 65/11/15 | 0.91 | 2026-11-27 | 9a66c64+dirty |
| BC+PPO (150 ep) | 0.346 ± 0.005 (seeds) | 3 | 0.45 ± 0.04 | 60.7/12.7/17.7 | 0.72 ± 0.13 | 2026-11-27 | 9a66c64+dirty |
| BC-only (150 ep) | 0.360 ± 1.424 (days) | 1 | 0.55 | 57/18/16 | 0.75 | 2026-11-27 | 9a66c64+dirty |
| BC_only_e150 | 0.360 ± 1.424 (days) | 1 | 0.55 | 57/18/16 | 0.75 | 2026-11-30 | e3f7685+dirty |
| DQN 500k | 0.395 ± 0.024 (seeds) | 3 | 0.79 ± 0.17 | 49.3/27.3/14.3 | 0.26 ± 0.22 | 2026-11-27 | e94295d+dirty |
| PPO 500k ent_coef=0 | 0.412 ± 0.008 (seeds) | 3 | 0.92 ± 0.06 | 17.7/8.7/64.7 | 0.00 ± 0.00 | 2026-11-27 | e94295d+dirty |
| SelfConsumption | 0.423 ± 1.508 (days) | 1 | 1.00 | 0/0/91 | 0.00 | 2026-11-27 | 35459f6+dirty |
| PriceThreshold | 0.779 ± 1.404 (days) | 1 | 3.53 | 8/57/26 | 3.42 | 2026-11-27 | 35459f6+dirty |
| Idle (no battery) | 1.540 ± 1.117 (days) | 1 | 8.96 | 8/83/0 | 0.00 | 2026-11-27 | 35459f6+dirty |

**Layer A (battery) - val_unseen (61 days, not used by the EvalCallback)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap (SC=1) | Better/worse/equal vs SC | Grid kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|
| LP optimum | 0.302 ± 1.480 (days) | 1 | 0.00 | 48/0/13 | 0.92 | 2026-11-27 | 35459f6+dirty |
| Mode expert (LP -> modes) | 0.341 ± 1.492 (days) | 1 | 0.25 | 45/8/8 | 1.10 | 2026-11-27 | 9a66c64+dirty |
| BC+PPO (150 ep) | 0.375 ± 0.008 (seeds) | 3 | 0.47 ± 0.05 | 41.0/8.3/11.7 | 0.85 ± 0.14 | 2026-11-27 | 9a66c64+dirty |
| BC-only (150 ep) | 0.392 ± 1.547 (days) | 1 | 0.58 | 38/12/11 | 0.96 | 2026-11-27 | 9a66c64+dirty |
| BC_only_e150 | 0.392 ± 1.547 (days) | 1 | 0.58 | 38/12/11 | 0.96 | 2026-11-30 | e3f7685+dirty |
| DQN 500k | 0.423 ± 0.029 (seeds) | 3 | 0.78 ± 0.19 | 34.0/17.7/9.3 | 0.36 ± 0.31 | 2026-11-27 | e94295d+dirty |
| PPO 500k ent_coef=0 | 0.444 ± 0.010 (seeds) | 3 | 0.91 ± 0.07 | 13.3/6.0/41.7 | 0.00 ± 0.00 | 2026-11-27 | e94295d+dirty |
| SelfConsumption | 0.458 ± 1.625 (days) | 1 | 1.00 | 0/0/61 | 0.00 | 2026-11-27 | 35459f6+dirty |
| PriceThreshold | 0.770 ± 1.518 (days) | 1 | 3.00 | 7/35/19 | 3.32 | 2026-11-27 | 35459f6+dirty |
| Idle (no battery) | 1.534 ± 1.169 (days) | 1 | 7.90 | 8/53/0 | 0.00 | 2026-11-27 | 35459f6+dirty |

**Layer A (battery) - test - FINAL** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap (SC=1) | Better/worse/equal vs SC | Grid kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|
| LP optimum | -1.013 ± 1.824 (days) | 1 | 0.00 | 191/0/131 | 0.40 | 2026-12-19 | 1d505e6 |
| MPC_LP | -0.978 ± 1.817 (days) | 1 | 0.20 | 176/83/63 | 0.40 | 2026-12-19 | 1d505e6 |
| BC+PPO (150 ep) | -0.967 ± 0.002 (seeds) | 3 | 0.26 ± 0.01 | 158.7/11.7/151.7 | 0.32 ± 0.04 | 2026-12-19 | 1d505e6 |
| DQN 500k | -0.921 ± 0.022 (seeds) | 3 | 0.51 ± 0.12 | 124.3/36.7/161.0 | 0.18 ± 0.17 | 2026-12-19 | 1d505e6 |
| PPO 500k ent_coef=0 | -0.920 ± 0.024 (seeds) | 3 | 0.52 ± 0.13 | 98.3/7.0/216.7 | 0.00 ± 0.00 | 2026-12-19 | 1d505e6 |
| SelfConsumption | -0.833 ± 1.943 (days) | 1 | 1.00 | 0/0/322 | 0.00 | 2026-12-19 | 1d505e6 |
| PriceThreshold | -0.598 ± 2.024 (days) | 1 | 2.31 | 15/113/194 | 1.71 | 2026-12-19 | 1d505e6 |
| Idle (no battery) | 0.447 ± 1.778 (days) | 1 | 8.11 | 14/308/0 | 0.00 | 2026-12-19 | 1d505e6 |

**Layer B (battery + EV) - val (91 days)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap (EV_SmartPV_dayplan=1) | Better/worse/equal vs EV_Immediate (older records) / EV_SmartPV_dayplan | Grid kWh/day | EV kWh/day | EV shortfall kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|---|---|
| LP optimum | 2.162 ± 2.240 (days) | 1 | 0.00 | 91/0/0 | 0.85 | 10.3 | 0.00 | 2026-11-27 | 35459f6+dirty |
| LP_no_batt_grid | 2.193 ± 2.287 (days) | 1 | 0.09 | 91/0/0 | 0.00 | 10.4 | 0.00 | 2026-11-27 | 35459f6+dirty |
| Mode expert (LP -> modes)+Shield | 2.374 ± 2.295 (days) | 1 | 0.63 | 85/5/1 | 1.12 | 12.8 | 0.00 | 2026-11-27 | 9a66c64+dirty |
| BC+PPO (Layer B)+Shield | 2.426 ± 0.012 (seeds) | 3 | 0.78 ± 0.04 | 86.3/4.7/0.0 | 0.70 ± 0.05 | 12.3 | 0.00 | 2026-11-27 | e94295d+dirty |
| Mode expert (LP -> modes) | 2.459 ± 2.467 (days) | 1 | 0.88 | 85/5/1 | 1.12 | 11.4 | 0.21 | 2026-11-27 | 35459f6+dirty |
| EV_SmartPV_dayplan | 2.500 ± 2.385 (days) | 1 | 1.00 | 90/0/1 | 0.00 | 11.2 | 0.00 | 2026-11-27 | 35459f6+dirty |
| BC-only (Layer B)+Shield | 2.524 ± 2.334 (days) | 1 | 1.07 | 84/7/0 | 0.89 | 12.2 | 0.00 | 2026-11-27 | e94295d+dirty |
| BC_only_layer_b_shield | 2.524 ± 2.334 (days) | 1 | 1.07 | 42/45/4 | 0.89 | 12.2 | 0.00 | 2026-11-30 | e3f7685+dirty |
| PPO 500k (Layer B)+Shield | 2.532 ± 0.020 (seeds) | 3 | 1.10 ± 0.06 | 85.0/6.0/0.0 | 0.00 ± 0.00 | 12.3 | 0.00 | 2026-11-27 | e94295d+dirty |
| PPO 500k (Layer B) | 2.572 ± 0.036 (seeds) | 3 | 1.21 ± 0.11 | 86.0/5.0/0.0 | 0.00 ± 0.00 | 10.9 | 0.14 | 2026-11-27 | e94295d+dirty |
| BC+PPO (Layer B) | 2.648 ± 0.016 (seeds) | 3 | 1.44 ± 0.05 | 84.7/6.3/0.0 | 0.74 ± 0.03 | 10.5 | 0.36 | 2026-11-27 | e94295d+dirty |
| EV_SmartCheapest | 2.652 ± 2.128 (days) | 1 | 1.45 | 86/1/4 | 0.00 | 10.2 | 0.00 | 2026-11-27 | 35459f6+dirty |
| DQN 500k (Layer B)+Shield | 2.660 ± 0.031 (seeds) | 3 | 1.48 ± 0.09 | 80.0/11.0/0.0 | 0.27 ± 0.12 | 12.4 | 0.00 | 2026-11-27 | e94295d+dirty |
| EV_PVFirst | 2.759 ± 2.527 (days) | 1 | 1.77 | 83/8/0 | 0.00 | 11.4 | 0.00 | 2026-11-27 | 35459f6+dirty |
| EV_SmartPV | 2.866 ± 2.426 (days) | 1 | 2.09 | 89/1/1 | 0.00 | 20.5 | 0.00 | 2026-11-27 | 35459f6+dirty |
| BC-only (Layer B) | 2.914 ± 3.249 (days) | 1 | 2.23 | 80/11/0 | 0.93 | 10.3 | 0.55 | 2026-11-27 | e94295d+dirty |
| DQN 500k (Layer B) | 3.119 ± 0.033 (seeds) | 3 | 2.84 ± 0.10 | 74.0/17.0/0.0 | 0.40 ± 0.12 | 10.3 | 0.65 | 2026-11-27 | e94295d+dirty |
| EV_Immediate | 4.109 ± 2.491 (days) | 1 | 5.77 | 0/0/91 | 0.00 | 20.1 | 0.00 | 2026-11-27 | 35459f6+dirty |
| Idle (EV_Immediate, no battery) | 5.224 ± 2.278 (days) | 1 | 9.08 | 8/83/0 | 0.00 | 20.1 | 0.00 | 2026-11-27 | 35459f6+dirty |

**Layer B (battery + EV) - val_unseen (61 days, not used by the EvalCallback)** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap (EV_SmartPV_dayplan=1) | Better/worse/equal vs EV_Immediate (older records) / EV_SmartPV_dayplan | Grid kWh/day | EV kWh/day | EV shortfall kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|---|---|
| LP optimum | 2.268 ± 2.310 (days) | 1 | 0.00 | 61/0/0 | 0.98 | 10.5 | 0.00 | 2026-11-27 | 35459f6+dirty |
| LP_no_batt_grid | 2.302 ± 2.358 (days) | 1 | 0.09 | 61/0/0 | 0.00 | 10.3 | 0.00 | 2026-11-27 | 35459f6+dirty |
| Mode expert (LP -> modes)+Shield | 2.483 ± 2.360 (days) | 1 | 0.56 | 60/0/1 | 1.25 | 12.9 | 0.00 | 2026-11-27 | 9a66c64+dirty |
| BC+PPO (Layer B)+Shield | 2.529 ± 0.016 (seeds) | 3 | 0.68 ± 0.04 | 61.0/0.0/0.0 | 0.88 ± 0.04 | 12.2 | 0.00 | 2026-11-27 | e94295d+dirty |
| Mode expert (LP -> modes) | 2.577 ± 2.531 (days) | 1 | 0.81 | 58/2/1 | 1.25 | 11.6 | 0.21 | 2026-11-27 | 35459f6+dirty |
| BC-only (Layer B)+Shield | 2.638 ± 2.444 (days) | 1 | 0.97 | 60/1/0 | 1.02 | 12.1 | 0.00 | 2026-11-27 | e94295d+dirty |
| BC_only_layer_b_shield | 2.638 ± 2.444 (days) | 1 | 0.97 | 31/27/3 | 1.02 | 12.1 | 0.00 | 2026-11-30 | e3f7685+dirty |
| EV_SmartPV_dayplan | 2.651 ± 2.459 (days) | 1 | 1.00 | 61/0/0 | 0.00 | 11.0 | 0.00 | 2026-11-27 | 35459f6+dirty |
| PPO 500k (Layer B)+Shield | 2.655 ± 0.031 (seeds) | 3 | 1.01 ± 0.08 | 60.0/1.0/0.0 | 0.00 ± 0.00 | 12.1 | 0.00 | 2026-11-27 | e94295d+dirty |
| PPO 500k (Layer B) | 2.707 ± 0.019 (seeds) | 3 | 1.15 ± 0.05 | 59.3/1.7/0.0 | 0.00 ± 0.00 | 10.9 | 0.15 | 2026-11-27 | e94295d+dirty |
| DQN 500k (Layer B)+Shield | 2.796 ± 0.033 (seeds) | 3 | 1.38 ± 0.09 | 57.7/3.3/0.0 | 0.26 ± 0.12 | 12.2 | 0.00 | 2026-11-27 | e94295d+dirty |
| EV_SmartCheapest | 2.806 ± 2.190 (days) | 1 | 1.41 | 58/1/2 | 0.00 | 9.9 | 0.00 | 2026-11-27 | 35459f6+dirty |
| BC+PPO (Layer B) | 2.825 ± 0.043 (seeds) | 3 | 1.46 ± 0.11 | 57.3/3.7/0.0 | 0.89 ± 0.02 | 10.6 | 0.44 | 2026-11-27 | e94295d+dirty |
| EV_PVFirst | 2.888 ± 2.547 (days) | 1 | 1.62 | 60/1/0 | 0.00 | 11.2 | 0.00 | 2026-11-27 | 35459f6+dirty |
| EV_SmartPV | 3.064 ± 2.485 (days) | 1 | 2.08 | 60/1/0 | 0.00 | 21.3 | 0.00 | 2026-11-27 | 35459f6+dirty |
| BC-only (Layer B) | 3.094 ± 3.444 (days) | 1 | 2.16 | 56/5/0 | 1.08 | 10.2 | 0.65 | 2026-11-27 | e94295d+dirty |
| DQN 500k (Layer B) | 3.303 ± 0.061 (seeds) | 3 | 2.70 ± 0.16 | 53.7/7.3/0.0 | 0.33 ± 0.15 | 10.3 | 0.71 | 2026-11-27 | e94295d+dirty |
| EV_Immediate | 4.332 ± 2.471 (days) | 1 | 5.39 | 0/0/61 | 0.00 | 20.7 | 0.00 | 2026-11-27 | 35459f6+dirty |
| Idle (EV_Immediate, no battery) | 5.406 ± 2.178 (days) | 1 | 8.20 | 8/53/0 | 0.00 | 20.7 | 0.00 | 2026-11-27 | 35459f6+dirty |

**Layer B (battery + EV) - test - FINAL** - best run per strategy (€/day net cost; ± over seeds if several seeds, else over days)

| Strategy | Net cost €/day | Seeds | Opt. gap (EV_SmartPV_dayplan=1) | Better/worse/equal vs EV_Immediate (older records) / EV_SmartPV_dayplan | Grid kWh/day | EV kWh/day | EV shortfall kWh/day | Date | Commit |
|---|---|---|---|---|---|---|---|---|---|
| LP optimum | 0.993 ± 2.508 (days) | 1 | 0.00 | 315/0/7 | 0.41 | 11.2 | 0.00 | 2026-12-19 | 1d505e6 |
| MPC_LP+Shield | 1.440 ± 2.556 (days) | 1 | 0.56 | 219/79/24 | 0.44 | 14.5 | 0.00 | 2026-12-19 | 1d505e6 |
| BC+PPO (Layer B)+Shield | 1.544 ± 0.022 (seeds) | 3 | 0.69 ± 0.03 | 175.7/120.7/25.7 | 0.22 ± 0.01 | 13.9 | 0.00 | 2026-12-19 | 1d505e6 |
| PPO 500k (Layer B)+Shield | 1.670 ± 0.084 (seeds) | 3 | 0.85 ± 0.11 | 145.3/143.7/33.0 | 0.00 ± 0.00 | 14.2 | 0.00 | 2026-12-19 | 1d505e6 |
| EV_SmartPV_dayplan | 1.788 ± 2.560 (days) | 1 | 1.00 | 0/0/322 | 0.00 | 12.9 | 0.12 | 2026-12-19 | 1d505e6 |
| DQN 500k (Layer B)+Shield | 1.852 ± 0.092 (seeds) | 3 | 1.08 ± 0.12 | 100.3/196.0/25.7 | 0.11 ± 0.05 | 14.0 | 0.00 | 2026-12-19 | 1d505e6 |
| EV_PVFirst | 1.921 ± 2.652 (days) | 1 | 1.17 | 66/202/54 | 0.00 | 13.6 | 0.00 | 2026-12-19 | 1d505e6 |
| EV_SmartCheapest | 2.027 ± 2.169 (days) | 1 | 1.30 | 11/103/208 | 0.00 | 10.4 | 0.00 | 2026-12-19 | 1d505e6 |
| EV_SmartPV | 2.827 ± 2.797 (days) | 1 | 2.31 | 10/218/94 | 0.00 | 21.5 | 0.12 | 2026-12-19 | 1d505e6 |
| EV_Immediate | 4.098 ± 2.532 (days) | 1 | 3.91 | 5/313/4 | 0.00 | 20.7 | 0.00 | 2026-12-19 | 1d505e6 |
| Idle (EV_Immediate, no battery) | 5.378 ± 2.530 (days) | 1 | 5.52 | 4/318/0 | 0.00 | 20.7 | 0.00 | 2026-12-19 | 1d505e6 |

_Tariff netzebw_2026_v2: 64 strategy/split results of earlier tariff versions (netzebw_2026_v1, secondary-source §14a windows) are hidden; they remain in runs.jsonl._
<!-- LEADERBOARD:END -->

## Current best per layer

- **Layer A (battery): CURRENT BEST = BC+PPO (150 ep)** on tariff netzebw_2026_v2 (official Netze BW 2026: NT 10-14, ST rest, HT 17-22, all quarters) - LP mode expert -> behaviour cloning 150 epochs -> PPO 300k steps (lr 1e-4, clip 0.1, ent_coef 0), 3 seeds, retrained on v2. val_unseen61 0.375 ± 0.008 €/day (SelfConsumption 0.458, LP 0.302, gap 0.47), val91 0.346 ± 0.005, grid charging 0.85 kWh/day (83 % of it in NT 10-14). Then DQN 500k 0.423 ± 0.029, plain PPO 0.444 ± 0.010. Config configs/bc_ppo_e150.yaml, models results/models/bc_ppo_e150/. v1 numbers are hidden but kept in runs.jsonl.
- **Layer B (battery + EV): CURRENT BEST = BC+PPO (Layer B)+Shield** on tariff v2 - val_unseen61 2.529 ± 0.016 €/day (best rule EV_SmartPV_dayplan 2.651, LP 2.268; 0.68 of the rule-to-LP headroom remains, i.e. 32 % closed), 0 of 54 departures missed; val91 2.426 ± 0.012. Unshielded BC+PPO is 2.825 ± 0.043 with about 9.7 of 54 departures missed, so the shield saves 0.297 €/day (cost of safety is NEGATIVE: a missed departure costs 0.79 €/kWh). Expert: LP -> modes, rolled out WITH the shield (executed actions stored in the dataset); gate +0.167 €/day vs EV_SmartPV_dayplan (threshold 0.10 unchanged), the unshielded expert (+0.073) failed. PPO 500k+Shield 2.655, DQN 500k+Shield 2.796. Headroom vs best rule 0.383 €/day (battery 0.034, EV/coordination 0.348). Configs configs/bc_ppo_layer_b.yaml (dataset.shielded_expert: true), models results/models/bc_ppo_layer_b/, tables results/layer_b_rl.md, results/layer_b_shield.md.
- Layer C (+ heat pump): not started.
- **Note:** BC+PPO is the best LEARNED agent; MPC_LP (rolling-horizon LP with noisy forecasts, A 0.321 / B+Shield 2.446 at 10 % noise on val_unseen61) is the stronger model-based baseline.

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
