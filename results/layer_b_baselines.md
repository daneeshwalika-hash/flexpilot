# Layer B baselines (v3: strongest rule)

| Strategy | val91 €/day | val_unseen61 €/day | Opt. gap (EV_SmartPV_dayplan = 1) | EV charged kWh/day (wallbox / stored) | Trip kWh/day | EV from PV kWh/day | EV in NT hours | EV shortfall kWh/day | Departures below target (val91) |
|---|---|---|---|---|---|---|---|---|---|
| Idle (EV_Immediate, no battery) | 5.224 ± 2.278 | 5.406 ± 2.178 | 9.08 | 20.1 / 18.1 | 6.7 | 0.09 | 0 % | 0.00 | 0 of 78 |
| EV_Immediate | 4.109 ± 2.491 | 4.332 ± 2.471 | 5.77 | 20.1 / 18.1 | 6.7 | 0.08 | 0 % | 0.00 | 0 of 78 |
| EV_PVFirst | 2.759 ± 2.527 | 2.888 ± 2.547 | 1.77 | 11.4 / 10.3 | 6.7 | 1.25 | 11 % | 0.00 | 0 of 78 |
| EV_SmartCheapest | 2.652 ± 2.128 | 2.806 ± 2.190 | 1.45 | 10.2 / 9.1 | 6.7 | 0.00 | 6 % | 0.00 | 0 of 78 |
| EV_SmartPV | 2.866 ± 2.426 | 3.064 ± 2.485 | 2.09 | 20.5 / 18.5 | 6.7 | 1.04 | 9 % | 0.00 | 0 of 78 |
| EV_SmartPV_dayplan | 2.500 ± 2.385 | 2.651 ± 2.459 | 1.00 | 11.2 / 10.1 | 6.7 | 1.04 | 11 % | 0.00 | 0 of 78 |
| LP optimum | 2.162 ± 2.240 | 2.268 ± 2.310 | 0.00 | 10.3 / 9.3 | 6.7 | 1.64 | 19 % | 0.00 | 0 of 78 |
| LP_no_batt_grid | 2.193 ± 2.287 | 2.302 ± 2.358 | 0.09 | 10.4 / 9.4 | 6.7 | 1.56 | 20 % | 0.00 | 0 of 78 |

Layer B = battery + EV; battery SoC 0.5 at 00:00, EV SoC at 00:00 = clip(0.8 - yesterday's trip / 60 kWh, 0.1, 1) (0.8 if no trip yesterday); deterministic rules. Net cost = bill + wear + EV shortfall penalty - terminal values. Opt. gap = (strategy - LP) / (EV_SmartPV_dayplan - LP) on val91 (strongest rule = 1.00, LP = 0.00). ± = std over days. 'Trip' = energy the trips used.

## Headroom decomposition

Best rule (cheapest on val_unseen61): **EV_SmartPV_dayplan**.

- val91: total headroom EV_SmartPV_dayplan - LP = 0.337 €/day = 123 €/year; battery arbitrage (LP_no_batt_grid - LP) = 0.030 €/day = 11 €/year; EV / coordination (EV_SmartPV_dayplan - LP_no_batt_grid) = 0.307 €/day = 112 €/year.
- val_unseen61: total headroom EV_SmartPV_dayplan - LP = 0.383 €/day = 140 €/year; battery arbitrage (LP_no_batt_grid - LP) = 0.034 €/day = 13 €/year; EV / coordination (EV_SmartPV_dayplan - LP_no_batt_grid) = 0.348 €/day = 127 €/year.

## Sanity checks (val91)

- Idle (EV_Immediate, no battery): (a) stored 18.06 - trips 6.68 - SoC change +11.38 = -0.0000 kWh/day OK; (b) SoC rise +11.38 <= 9.9 kWh (one FAST hour) above, not enforced; terminal credit +2.99 €/day
- EV_Immediate: (a) stored 18.06 - trips 6.68 - SoC change +11.38 = -0.0000 kWh/day OK; (b) SoC rise +11.38 <= 9.9 kWh (one FAST hour) above, not enforced; terminal credit +2.99 €/day
- EV_PVFirst: (a) stored 10.26 - trips 6.68 - SoC change +3.58 = -0.0000 kWh/day OK; (b) SoC rise +3.58 <= 9.9 kWh (one FAST hour) OK; terminal credit +0.83 €/day
- EV_SmartCheapest: (a) stored 9.14 - trips 6.68 - SoC change +2.45 = -0.0000 kWh/day OK; (b) SoC rise +2.45 <= 9.9 kWh (one FAST hour) OK; terminal credit +0.55 €/day
- EV_SmartPV: (a) stored 18.45 - trips 6.68 - SoC change +11.77 = +0.0000 kWh/day OK; (b) SoC rise +11.77 <= 9.9 kWh (one FAST hour) above, not enforced; terminal credit +3.08 €/day
- EV_SmartPV_dayplan: (a) stored 10.07 - trips 6.68 - SoC change +3.39 = +0.0000 kWh/day OK; (b) SoC rise +3.39 <= 9.9 kWh (one FAST hour) OK; terminal credit +0.78 €/day
- LP optimum: (a) stored 9.29 - trips 6.68 - SoC change +2.61 = -0.0000 kWh/day OK; (b) SoC rise +2.61 <= 9.9 kWh (one FAST hour) OK; terminal credit +0.66 €/day
- LP_no_batt_grid: (a) stored 9.36 - trips 6.68 - SoC change +2.68 = +0.0000 kWh/day OK; (b) SoC rise +2.68 <= 9.9 kWh (one FAST hour) OK; terminal credit +0.66 €/day
