**Layer A (battery), val_unseen** (v1 = old §14a windows, v2 = Netze BW 2026; gaps relative to each tariff's own reference)

| Strategy | v1 €/day | v2 €/day | Δ v2-v1 | v1 gap | v2 gap | v1 grid kWh/day | v2 grid kWh/day |
|---|---|---|---|---|---|---|---|
| LP optimum | 0.299 | 0.302 | +0.002 | 0.00 | 0.00 | 1.07 | 0.92 |
| Mode expert (LP -> modes) | 0.342 | - | - | 0.22 | - | 1.17 | - |
| BC+PPO (150 ep) | 0.406 ± 0.014 | - | - | 0.56 | - | 0.67 | - |
| BC+PPO (30 ep) | 0.410 ± 0.013 | - | - | 0.57 | - | 0.36 | - |
| BC-only (30 ep) | 0.438 | - | - | 0.72 | - | 0.49 | - |
| BC-only (150 ep) | 0.438 | - | - | 0.72 | - | 0.85 | - |
| SelfConsumption | 0.492 | 0.458 | -0.034 | 1.00 | 1.00 | 0.00 | 0.00 |
| DQN 500k | 0.463 ± 0.007 | - | - | 0.85 | - | 0.14 | - |
| PPO 500k ent_coef=0.01 | 0.487 ± 0.011 | - | - | 0.98 | - | 0.00 | - |
| PPO 500k ent_coef=0 | 0.489 ± 0.008 | - | - | 0.99 | - | 0.00 | - |
| PPO (seed 42, 500k steps) | 0.499 | - | - | 1.04 | - | 0.00 | - |
| Q-learning (tabular) | 0.736 ± 0.138 | - | - | 2.27 | - | 0.80 | - |
| PriceThreshold | 1.220 | 0.770 | -0.450 | 4.79 | 3.00 | 5.64 | 3.32 |
| Idle (no battery) | 1.565 | 1.534 | -0.031 | 6.59 | 7.90 | 0.00 | 0.00 |

**Layer B (battery + EV), val_unseen** (v1 = old §14a windows, v2 = Netze BW 2026; gaps relative to each tariff's own reference)

| Strategy | v1 €/day | v2 €/day | Δ v2-v1 | v1 gap | v2 gap | v1 grid kWh/day | v2 grid kWh/day | v2 missed departures/seed-mean | v2 EV shortfall kWh/day |
|---|---|---|---|---|---|---|---|---|---|
| Mode expert (LP -> modes)+Shield | 2.109 | - | - | 0.08 | - | 1.26 | - | - | - |
| BC+PPO (Layer B) | 2.134 ± 0.052 | - | - | 0.09 | - | 0.30 | - | - | - |
| BC+PPO (Layer B)+Shield | 2.144 ± 0.039 | - | - | 0.09 | - | 0.24 | - | - | - |
| BC-only (Layer B)+Shield | 2.243 | - | - | 0.13 | - | 0.92 | - | - | - |
| PPO 500k (Layer B)+Shield | 2.249 ± 0.037 | - | - | 0.13 | - | 0.00 | - | - | - |
| PPO 500k (Layer B) | 2.259 ± 0.045 | - | - | 0.13 | - | 0.00 | - | - | - |
| LP optimum | 1.886 | 2.268 | +0.382 | 0.00 | 0.00 | 1.09 | 0.98 | 0.0 | 0.00 |
| LP_no_batt_grid | 1.946 | 2.302 | +0.357 | 0.02 | 0.02 | 0.00 | 0.00 | 0.0 | 0.00 |
| BC-only (Layer B) | 2.305 | - | - | 0.15 | - | 1.00 | - | - | - |
| DQN 500k (Layer B)+Shield | 2.495 ± 0.098 | - | - | 0.22 | - | 0.13 | - | - | - |
| Mode expert (LP -> modes) | 2.070 | 2.577 | +0.508 | 0.07 | 0.15 | 1.26 | 1.25 | 9.0 | 0.21 |
| EV_SmartPV_dayplan | 2.275 | 2.651 | +0.376 | 0.14 | 0.19 | 0.00 | 0.00 | 0.0 | 0.00 |
| EV_SmartCheapest | 2.459 | 2.806 | +0.347 | 0.21 | 0.26 | 0.00 | 0.00 | 0.0 | 0.00 |
| EV_PVFirst | 3.173 | 2.888 | -0.286 | 0.46 | 0.30 | 0.00 | 0.00 | 0.0 | 0.00 |
| DQN 500k (Layer B) | 2.982 ± 0.113 | - | - | 0.39 | - | 0.14 | - | - | - |
| EV_SmartPV | 2.938 | 3.064 | +0.126 | 0.38 | 0.39 | 0.00 | 0.00 | 0.0 | 0.00 |
| EV_Immediate | 4.662 | 4.332 | -0.330 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0 | 0.00 |
| Idle (EV_Immediate, no battery) | 5.733 | 5.406 | -0.328 | 1.39 | 1.52 | 0.00 | 0.00 | 0.0 | 0.00 |
