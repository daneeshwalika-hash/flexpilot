# Layer B baselines (v3: strongest rule)

| Strategy | val91 €/day | val_unseen61 €/day | Opt. gap (vs EV_Immediate) | EV charged kWh/day (wallbox / stored) | Trip kWh/day | EV from PV kWh/day | EV in NT hours | EV shortfall kWh/day | Departures below target (val91) |
|---|---|---|---|---|---|---|---|---|---|
| Idle (EV_Immediate, no battery) | 5.514 ± 2.462 | 5.733 ± 2.356 | 1.43 | 20.1 / 18.1 | 6.7 | 0.09 | 10 % | 0.00 | 0 of 78 |
| EV_Immediate | 4.402 ± 2.676 | 4.662 ± 2.643 | 1.00 | 20.1 / 18.1 | 6.7 | 0.08 | 10 % | 0.00 | 0 of 78 |
| EV_PVFirst | 3.063 ± 2.772 | 3.173 ± 2.797 | 0.49 | 11.4 / 10.3 | 6.7 | 1.25 | 6 % | 0.00 | 0 of 78 |
| EV_SmartCheapest | 2.311 ± 2.154 | 2.459 ± 2.249 | 0.20 | 10.2 / 9.1 | 6.7 | 0.00 | 100 % | 0.00 | 0 of 78 |
| EV_SmartPV | 2.738 ± 2.503 | 2.938 ± 2.610 | 0.36 | 20.9 / 18.8 | 6.7 | 0.80 | 54 % | 0.00 | 0 of 78 |
| EV_SmartPV_dayplan | 2.134 ± 2.442 | 2.275 ± 2.560 | 0.13 | 11.2 / 10.1 | 6.7 | 1.04 | 91 % | 0.00 | 0 of 78 |
| LP optimum | 1.792 ± 2.192 | 1.886 ± 2.290 | 0.00 | 10.0 / 9.0 | 6.7 | 1.53 | 85 % | 0.00 | 0 of 78 |
| LP_no_batt_grid | 1.846 ± 2.273 | 1.946 ± 2.375 | 0.02 | 10.1 / 9.1 | 6.7 | 1.50 | 84 % | 0.00 | 0 of 78 |

Layer B = battery + EV; battery SoC 0.5 at 00:00, EV SoC at 00:00 = clip(0.8 - yesterday's trip / 60 kWh, 0.1, 1) (0.8 if no trip yesterday); deterministic rules. Net cost = bill + wear + EV shortfall penalty - terminal values. Opt. gap = (strategy - LP) / (EV_Immediate - LP) on val91. ± = std over days. 'Trip' = energy the trips used.

## Headroom decomposition

Best rule (cheapest on val_unseen61): **EV_SmartPV_dayplan**.

- val91: total headroom EV_SmartPV_dayplan - LP = 0.343 €/day = 125 €/year; battery arbitrage (LP_no_batt_grid - LP) = 0.055 €/day = 20 €/year; EV / coordination (EV_SmartPV_dayplan - LP_no_batt_grid) = 0.288 €/day = 105 €/year.
- val_unseen61: total headroom EV_SmartPV_dayplan - LP = 0.389 €/day = 142 €/year; battery arbitrage (LP_no_batt_grid - LP) = 0.060 €/day = 22 €/year; EV / coordination (EV_SmartPV_dayplan - LP_no_batt_grid) = 0.329 €/day = 120 €/year.

## Sanity checks (val91)

- Idle (EV_Immediate, no battery): (a) stored 18.06 - trips 6.68 - SoC change +11.38 = -0.0000 kWh/day OK; (b) SoC rise +11.38 <= 9.9 kWh (one FAST hour) above, not enforced; terminal credit +2.92 €/day
- EV_Immediate: (a) stored 18.06 - trips 6.68 - SoC change +11.38 = -0.0000 kWh/day OK; (b) SoC rise +11.38 <= 9.9 kWh (one FAST hour) above, not enforced; terminal credit +2.92 €/day
- EV_PVFirst: (a) stored 10.26 - trips 6.68 - SoC change +3.58 = -0.0000 kWh/day OK; (b) SoC rise +3.58 <= 9.9 kWh (one FAST hour) OK; terminal credit +0.77 €/day
- EV_SmartCheapest: (a) stored 9.14 - trips 6.68 - SoC change +2.45 = -0.0000 kWh/day OK; (b) SoC rise +2.45 <= 9.9 kWh (one FAST hour) OK; terminal credit +0.47 €/day
- EV_SmartPV: (a) stored 18.78 - trips 6.68 - SoC change +12.09 = +0.0000 kWh/day OK; (b) SoC rise +12.09 <= 9.9 kWh (one FAST hour) above, not enforced; terminal credit +3.11 €/day
- EV_SmartPV_dayplan: (a) stored 10.07 - trips 6.68 - SoC change +3.39 = +0.0000 kWh/day OK; (b) SoC rise +3.39 <= 9.9 kWh (one FAST hour) OK; terminal credit +0.72 €/day
- LP optimum: (a) stored 8.99 - trips 6.68 - SoC change +2.31 = +0.0000 kWh/day OK; (b) SoC rise +2.31 <= 9.9 kWh (one FAST hour) OK; terminal credit +0.59 €/day
- LP_no_batt_grid: (a) stored 9.12 - trips 6.68 - SoC change +2.44 = +0.0000 kWh/day OK; (b) SoC rise +2.44 <= 9.9 kWh (one FAST hour) OK; terminal credit +0.62 €/day
