# Layer B: cost of the EV safety shield

| Strategy | val91 €/day | val_unseen61 €/day | Opt. gap vs EV_SmartPV_dayplan | Better/worse/equal vs EV_SmartPV_dayplan | Departures below target | EV shortfall kWh/day | Shield overrides/day | Cost of safety €/day (val91 / val_unseen61) |
|---|---|---|---|---|---|---|---|---|
| EV_SmartPV_dayplan (best rule) | 2.500 | 2.651 | 1.00 | 0/0/61 | 0 of 54 | 0.00 | 0.00 |  |
| PPO 500k (Layer B) | 2.572 ± 0.036 | 2.707 ± 0.019 | 1.15 ± 0.05 | 23.0/32.7/5.3 | 8/6/6 of 54 | 0.15 ± 0.05 | 0.00 ± 0.00 |  |
| PPO 500k (Layer B)+Shield | 2.532 ± 0.020 | 2.655 ± 0.031 | 1.01 ± 0.08 | 21.7/34.0/5.3 | 0/0/0 of 54 | 0.00 ± 0.00 | 0.11 ± 0.02 | -0.040 / -0.051 |
| Mode expert (LP -> modes) | 2.459 | 2.577 | 0.81 | 36/16/9 | 9 of 54 | 0.21 | 0.00 |  |
| Mode expert (LP -> modes)+Shield | 2.374 | 2.483 | 0.56 | 37/15/9 | 0 of 54 | 0.00 | 0.15 | -0.085 / -0.094 |
| BC-only (Layer B) | 2.914 | 3.094 | 2.16 | 29/29/3 | 10 of 54 | 0.65 | 0.00 |  |
| BC-only (Layer B)+Shield | 2.524 | 2.638 | 0.97 | 31/27/3 | 0 of 54 | 0.00 | 0.18 | -0.390 / -0.456 |
| BC+PPO (Layer B) | 2.648 ± 0.016 | 2.825 ± 0.043 | 1.46 ± 0.11 | 35.7/21.3/4.0 | 9/10/10 of 54 | 0.44 ± 0.07 | 0.00 ± 0.00 |  |
| BC+PPO (Layer B)+Shield | 2.426 ± 0.012 | 2.529 ± 0.016 | 0.68 ± 0.04 | 38.0/19.0/4.0 | 0/0/0 of 54 | 0.00 ± 0.00 | 0.16 ± 0.01 | -0.222 / -0.297 |
| LP | 2.162 | 2.268 | 0.00 | 59/0/2 | 0 of 54 | 0.00 | 0.00 |  |

Layer B, val split, battery SoC 0.5, EV start = nominal. Net cost = bill + wear + EV shortfall penalty - terminal values. Shield: forces EV FAST when the target would no longer be reachable (margin 0.5 kWh), battery action unchanged, no retraining. Columns after val_unseen61 are val_unseen61 (61 days); 'Departures below target' per seed as a/b/c. ± = std over the 3 seeds (multi-seed rows only). Best rule = EV_SmartPV_dayplan.
