# Layer B: rules vs RL

| Strategy | val91 €/day | val_unseen61 €/day | Opt. gap vs EV_SmartPV_dayplan | Better/worse/equal vs EV_SmartPV_dayplan | EV from PV kWh/day | EV in NT hours | Battery grid-charge kWh/day | EV shortfall kWh/day | Departures below target |
|---|---|---|---|---|---|---|---|---|---|
| EV_Immediate | 4.109 | 4.332 | 5.39 | 0/61/0 | 0.09 | 0 % | 0.00 | 0.00 | 0 of 54 |
| EV_SmartCheapest | 2.652 | 2.806 | 1.41 | 0/8/53 | 0.00 | 4 % | 0.00 | 0.00 | 0 of 54 |
| EV_SmartPV | 2.866 | 3.064 | 2.08 | 3/46/12 | 1.08 | 6 % | 0.00 | 0.00 | 0 of 54 |
| EV_SmartPV_dayplan (best rule) | 2.500 | 2.651 | 1.00 | 0/0/61 | 1.08 | 9 % | 0.00 | 0.00 | 0 of 54 |
| PPO 500k (3 seeds) | 2.572 ± 0.036 | 2.707 ± 0.019 | 1.15 ± 0.05 | 23.0/32.7/5.3 | 1.56 ± 0.25 | 8 ± 4 % | 0.00 ± 0.00 | 0.15 ± 0.05 | 8/6/6 of 54 |
| Mode expert | 2.459 | 2.577 | 0.81 | 36/16/9 | 1.65 | 17 % | 1.25 | 0.21 | 9 of 54 |
| BC-only | 2.914 | 3.094 | 2.16 | 29/29/3 | 1.71 | 12 % | 1.08 | 0.65 | 10 of 54 |
| BC+PPO (3 seeds) | 2.648 ± 0.016 | 2.825 ± 0.043 | 1.46 ± 0.11 | 35.7/21.3/4.0 | 1.61 ± 0.06 | 13 ± 2 % | 0.89 ± 0.02 | 0.44 ± 0.07 | 9/10/10 of 54 |
| LP | 2.162 | 2.268 | 0.00 | 59/0/2 | 1.73 | 18 % | 0.98 | 0.00 | 0 of 54 |

Layer B (battery + EV), consistent EV start, battery SoC 0.5. Net cost €/day = bill + wear + EV shortfall penalty - terminal values. Best rule = EV_SmartPV_dayplan (cheapest rule on val_unseen61). Gap = (strategy - LP) / (EV_SmartPV_dayplan - LP), better/worse/equal = paired days vs EV_SmartPV_dayplan. All columns after val_unseen61 refer to val_unseen61 (61 days). ± = std over the 3 seeds (multi-seed rows only); single policies are shown without ±. 'Departures below target' of the 3 seeds as a/b/c.
