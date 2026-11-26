# Layer B: cost of the EV safety shield

| Strategy | val91 €/day | val_unseen61 €/day | Opt. gap vs EV_SmartPV_dayplan | Better/worse/equal vs EV_SmartPV_dayplan | Departures below target | EV shortfall kWh/day | Shield overrides/day | Cost of safety €/day (val91 / val_unseen61) |
|---|---|---|---|---|---|---|---|---|
| EV_SmartPV_dayplan (best rule) | 2.134 | 2.275 | 1.00 | 0/0/61 | 0 of 54 | 0.00 | 0.00 |  |
| PPO 500k (Layer B) | 2.110 ± 0.030 | 2.259 ± 0.045 | 0.96 ± 0.12 | 19.7/40.3/1.0 | 1/0/0 of 54 | 0.02 ± 0.03 | 0.00 ± 0.00 |  |
| PPO 500k (Layer B)+Shield | 2.103 ± 0.028 | 2.249 ± 0.037 | 0.93 ± 0.10 | 19.7/40.3/1.0 | 0/0/0 of 54 | 0.00 ± 0.00 | 0.01 ± 0.01 | -0.007 / -0.010 |
| Mode expert (LP -> modes) | 1.971 | 2.070 | 0.47 | 38/15/8 | 7 of 54 | 0.10 | 0.00 |  |
| Mode expert (LP -> modes)+Shield | 2.026 | 2.109 | 0.57 | 37/16/8 | 0 of 54 | 0.00 | 0.11 | +0.056 / +0.039 |
| BC-only (Layer B) | 2.240 | 2.305 | 1.08 | 31/25/5 | 10 of 54 | 0.26 | 0.00 |  |
| BC-only (Layer B)+Shield | 2.173 | 2.243 | 0.92 | 32/24/5 | 0 of 54 | 0.00 | 0.16 | -0.067 / -0.063 |
| BC+PPO (Layer B) | 2.010 ± 0.035 | 2.134 ± 0.052 | 0.64 ± 0.13 | 43.7/14.3/3.0 | 4/5/5 of 54 | 0.09 ± 0.03 | 0.00 ± 0.00 |  |
| BC+PPO (Layer B)+Shield | 2.051 ± 0.038 | 2.144 ± 0.039 | 0.66 ± 0.10 | 43.3/14.7/3.0 | 0/0/0 of 54 | 0.00 ± 0.00 | 0.08 ± 0.01 | +0.041 / +0.010 |
| LP | 1.792 | 1.886 | 0.00 | 55/0/6 | 0 of 54 | 0.00 | 0.00 |  |

Layer B, val split, battery SoC 0.5, EV start = nominal. Net cost = bill + wear + EV shortfall penalty - terminal values. Shield: forces EV FAST when the target would no longer be reachable (margin 0.5 kWh), battery action unchanged, no retraining. Columns after val_unseen61 are val_unseen61 (61 days); 'Departures below target' per seed as a/b/c. ± = std over the 3 seeds (multi-seed rows only). Best rule = EV_SmartPV_dayplan.
