# Layer B baselines

### val (91 days)

| Strategy | Net cost €/day | Opt. gap | Better/worse/equal vs EV_Immediate | Battery grid-charge kWh/day | EV kWh/day (grid / PV) | EV in NT hours | EV shortfall kWh/day | Departures below target |
|---|---|---|---|---|---|---|---|---|
| Idle (EV_Immediate, no battery) | 5.957 ± 2.312 | 1.36 | 8/83/0 | 0.00 | 32.0 (31.9 / 0.1) | 34 % | 0.00 | 0 of 78 (0 %) |
| EV_Immediate | 4.845 ± 2.548 | 1.00 | 0/0/91 | 0.00 | 32.0 (32.0 / 0.1) | 34 % | 0.00 | 0 of 78 (0 %) |
| EV_PVFirst | 3.607 ± 3.022 | 0.60 | 81/10/0 | 0.00 | 20.2 (18.9 / 1.3) | 13 % | 0.00 | 0 of 78 (0 %) |
| EV_SmartCheapest | 2.217 ± 2.024 | 0.14 | 91/0/0 | 0.00 | 18.9 (18.9 / 0.0) | 100 % | 0.00 | 0 of 78 (0 %) |
| LP optimum | 1.787 ± 2.243 | 0.00 | 91/0/0 | 0.99 | 18.7 (17.0 / 1.7) | 91 % | 0.00 | 0 of 78 (0 %) |

### val_unseen (61 days)

| Strategy | Net cost €/day | Opt. gap | Better/worse/equal vs EV_Immediate | Battery grid-charge kWh/day | EV kWh/day (grid / PV) | EV in NT hours | EV shortfall kWh/day | Departures below target |
|---|---|---|---|---|---|---|---|---|
| Idle (EV_Immediate, no battery) | 6.045 ± 2.234 | 1.35 | 8/53/0 | 0.00 | 32.5 (32.4 / 0.1) | 34 % | 0.00 | 0 of 54 (0 %) |
| EV_Immediate | 4.973 ± 2.546 | 1.00 | 0/0/61 | 0.00 | 32.5 (32.4 / 0.1) | 34 % | 0.00 | 0 of 54 (0 %) |
| EV_PVFirst | 3.759 ± 3.040 | 0.61 | 54/7/0 | 0.00 | 20.9 (19.5 / 1.4) | 10 % | 0.00 | 0 of 54 (0 %) |
| EV_SmartCheapest | 2.347 ± 2.099 | 0.15 | 61/0/0 | 0.00 | 19.5 (19.5 / 0.0) | 100 % | 0.00 | 0 of 54 (0 %) |
| LP optimum | 1.875 ± 2.359 | 0.00 | 61/0/0 | 1.09 | 19.3 (17.5 / 1.8) | 91 % | 0.00 | 0 of 54 (0 %) |

Layer B = battery + EV, start SoC 0.5 (battery and EV), deterministic rules. Net cost = bill + wear + EV shortfall penalty - terminal values. Opt. gap = (strategy - LP) / (EV_Immediate - LP). ± = std over days.

## Sanity checks

- Average trip energy per day: 6.68 kWh (weekday mean 7.2, weekend trips 50 %).
- EV_SmartCheapest: average charged energy stored in the EV battery 16.97 kWh/day (wallbox 18.86 kWh x efficiency 0.9); trip 6.68 + EV SoC change +10.29 = 16.97 kWh/day (energy balance, difference -0.000).
- LP: average EV shortfall 0.0000 kWh/day, departures below target 0.
- Headroom EV_SmartCheapest - LP: 0.430 €/day = 157 €/year (val, 91 days).
