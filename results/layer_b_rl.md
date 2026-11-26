# Layer B: rules vs RL

| Strategy | val91 €/day | val_unseen61 €/day | Opt. gap vs EV_SmartPV_dayplan | Better/worse/equal vs EV_SmartPV_dayplan | EV from PV kWh/day | EV in NT hours | Battery grid-charge kWh/day | EV shortfall kWh/day | Departures below target |
|---|---|---|---|---|---|---|---|---|---|
| EV_Immediate | 4.402 | 4.662 | 7.13 | 0/61/0 | 0.09 | 8 % | 0.00 | 0.00 | 0 of 54 |
| EV_SmartCheapest | 2.311 | 2.459 | 1.47 | 0/8/53 | 0.00 | 100 % | 0.00 | 0.00 | 0 of 54 |
| EV_SmartPV | 2.738 | 2.938 | 2.70 | 2/49/10 | 0.90 | 50 % | 0.00 | 0.00 | 0 of 54 |
| EV_SmartPV_dayplan (best rule) | 2.134 | 2.275 | 1.00 | 0/0/61 | 1.08 | 90 % | 0.00 | 0.00 | 0 of 54 |
| PPO 500k (3 seeds) | 2.110 ± 0.030 | 2.259 ± 0.045 | 0.96 ± 0.12 | 19.7/40.3/1.0 | 1.30 ± 0.15 | 93 ± 1 % | 0.00 ± 0.00 | 0.02 ± 0.03 | 1/0/0 of 54 |
| Mode expert | 1.971 | 2.070 | 0.47 | 38/15/8 | 1.50 | 85 % | 1.26 | 0.10 | 7 of 54 |
| BC-only | 2.240 | 2.305 | 1.08 | 31/25/5 | 1.54 | 85 % | 1.00 | 0.26 | 10 of 54 |
| BC+PPO (3 seeds) | 2.010 ± 0.035 | 2.134 ± 0.052 | 0.64 ± 0.13 | 43.7/14.3/3.0 | 1.55 ± 0.09 | 87 ± 1 % | 0.30 ± 0.13 | 0.09 ± 0.03 | 4/5/5 of 54 |
| LP | 1.792 | 1.886 | 0.00 | 55/0/6 | 1.59 | 84 % | 1.09 | 0.00 | 0 of 54 |

Layer B (battery + EV), consistent EV start, battery SoC 0.5. Net cost €/day = bill + wear + EV shortfall penalty - terminal values. Best rule = EV_SmartPV_dayplan (cheapest rule on val_unseen61). Gap = (strategy - LP) / (EV_SmartPV_dayplan - LP), better/worse/equal = paired days vs EV_SmartPV_dayplan. All columns after val_unseen61 refer to val_unseen61 (61 days). ± = std over the 3 seeds (multi-seed rows only); single policies are shown without ±. 'Departures below target' of the 3 seeds as a/b/c.
