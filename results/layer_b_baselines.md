# Layer B baselines (consistent EV start v2)

**SANITY CHECK FAILED: EV_SmartCheapest: EV stored 9.14 kWh/day is not within ±10 % of the trip energy 6.68 kWh/day**

**SANITY CHECK FAILED: LP optimum: EV stored 8.99 kWh/day is not within ±10 % of the trip energy 6.68 kWh/day**

| Strategy | val91 €/day | val_unseen61 €/day | Opt. gap (vs EV_Immediate) | EV charged kWh/day (wallbox / stored) | Trip kWh/day | EV in NT hours | EV shortfall kWh/day | Departures below target (val91) |
|---|---|---|---|---|---|---|---|---|
| Idle (EV_Immediate, no battery) | 5.514 ± 2.462 | 5.733 ± 2.356 | 1.43 | 20.1 / 18.1 | 6.7 | 10 % | 0.00 | 0 of 78 |
| EV_Immediate | 4.402 ± 2.676 | 4.662 ± 2.643 | 1.00 | 20.1 / 18.1 | 6.7 | 10 % | 0.00 | 0 of 78 |
| EV_PVFirst | 3.063 ± 2.772 | 3.173 ± 2.797 | 0.49 | 11.4 / 10.3 | 6.7 | 6 % | 0.00 | 0 of 78 |
| EV_SmartCheapest | 2.311 ± 2.154 | 2.459 ± 2.249 | 0.20 | 10.2 / 9.1 | 6.7 | 100 % | 0.00 | 0 of 78 |
| LP optimum | 1.792 ± 2.192 | 1.886 ± 2.290 | 0.00 | 10.0 / 9.0 | 6.7 | 85 % | 0.00 | 0 of 78 |
| LP_no_batt_grid | 1.846 ± 2.273 | 1.946 ± 2.375 | 0.02 | 10.1 / 9.1 | 6.7 | 84 % | 0.00 | 0 of 78 |

Layer B = battery + EV; battery SoC 0.5 at 00:00, EV SoC at 00:00 = clip(0.8 - yesterday's trip / 60 kWh, 0.1, 1) (0.8 if no trip yesterday); deterministic rules. Net cost = bill + wear + EV shortfall penalty - terminal values. Opt. gap = (strategy - LP) / (EV_Immediate - LP) on val91. ± = std over days. 'Trip' = energy the trips used.

## Headroom decomposition

- val91: total headroom EV_SmartCheapest - LP = 0.519 €/day = 190 €/year; battery arbitrage (LP_no_batt_grid - LP) = 0.055 €/day = 20 €/year; EV / coordination (EV_SmartCheapest - LP_no_batt_grid) = 0.465 €/day = 170 €/year.
- val_unseen61: total headroom EV_SmartCheapest - LP = 0.573 €/day = 209 €/year; battery arbitrage (LP_no_batt_grid - LP) = 0.060 €/day = 22 €/year; EV / coordination (EV_SmartCheapest - LP_no_batt_grid) = 0.513 €/day = 187 €/year.

## Sanity checks (val91)

- Idle (EV_Immediate, no battery): wallbox 20.07 kWh/day x 0.9 = stored 18.06 kWh/day vs trips 6.68 kWh/day (+170.2 %), mean EV SoC change +11.38 kWh/day (terminal credit +2.92 €/day) - OUTSIDE ±10 %
- EV_Immediate: wallbox 20.07 kWh/day x 0.9 = stored 18.06 kWh/day vs trips 6.68 kWh/day (+170.2 %), mean EV SoC change +11.38 kWh/day (terminal credit +2.92 €/day) - OUTSIDE ±10 %
- EV_PVFirst: wallbox 11.40 kWh/day x 0.9 = stored 10.26 kWh/day vs trips 6.68 kWh/day (+53.5 %), mean EV SoC change +3.58 kWh/day (terminal credit +0.77 €/day) - OUTSIDE ±10 %
- EV_SmartCheapest: wallbox 10.15 kWh/day x 0.9 = stored 9.14 kWh/day vs trips 6.68 kWh/day (+36.7 %), mean EV SoC change +2.45 kWh/day (terminal credit +0.47 €/day) - OUTSIDE ±10 %
- LP optimum: wallbox 9.99 kWh/day x 0.9 = stored 8.99 kWh/day vs trips 6.68 kWh/day (+34.5 %), mean EV SoC change +2.31 kWh/day (terminal credit +0.59 €/day) - OUTSIDE ±10 %
- LP_no_batt_grid: wallbox 10.13 kWh/day x 0.9 = stored 9.12 kWh/day vs trips 6.68 kWh/day (+36.4 %), mean EV SoC change +2.44 kWh/day (terminal credit +0.62 €/day) - OUTSIDE ±10 %
