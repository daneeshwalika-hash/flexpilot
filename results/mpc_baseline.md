# MPC baseline: rolling-horizon LP with noisy forecasts (val_unseen61, tariff netzebw_2026_v2)

Evaluation only. MPC_LP re-solves the LP of `lp_optimum.solve_day` every hour from the real current state (battery SoC; Layer B also EV SoC and availability) to the end of the day, with exact prices, the §14a tariff v2, the env's asymmetric terminal value (against the day's 00:00 energy, whole-day p_min / p_mean) and noisy PV/load forecasts (hours +1..+6 taken from the agents' observation, later hours drawn from the same noise model with the same reset seed); only the first hour is executed and mapped to the closest discrete action like the mode expert. Layer B: MPC_LP and BC+PPO run behind the EV safety shield. Levels > 0: 5 noise seeds, mean per day. ± for MPC_LP is over noise seeds (it has no model seeds); ± for BC+PPO is over its 3 model seeds. Opt. gap = (cost - LP) / (best rule - LP) (`brain.optimality_gap`). Paired CI: per-day bootstrap, 10,000 resamples, seed 0; difference = strategy - reference (negative = strategy cheaper). Wall-clock seconds per day on this machine (CPU, one process), including model loading / LP building.

## Layer A

| Strategy | Noise | Cost €/day | ± over | Opt. gap (SelfConsumption=1) | Wall-clock s/day |
|---|---|---|---|---|---|
| MPC_LP | 0% | 0.315 | - | 0.09 | 0.17 |
| MPC_LP | 10% | 0.321 ± 0.003 | noise seeds (5) | 0.12 | 0.18 |
| MPC_LP | 25% | 0.342 ± 0.007 | noise seeds (5) | 0.26 | 0.17 |
| BC+PPO (150 ep) | 0% | 0.379 ± 0.008 | model seeds (3) | 0.49 | 0.011 |
| BC+PPO (150 ep) | 10% | 0.377 ± 0.008 | model seeds (3) | 0.48 | 0.008 |
| BC+PPO (150 ep) | 25% | 0.378 ± 0.009 | model seeds (3) | 0.49 | 0.007 |
| SelfConsumption (rule, no forecast) | all | 0.458 | - | 1.00 | 0.003 |
| LP optimum (perfect foresight) | - | 0.302 | - | 0.00 | 0.014 |

MPC solver fallbacks (no solution): 0.

**Paired differences per day (61 days)**

| Comparison (strategy - reference) | Mean diff €/day | 95 % CI | Better / worse / equal days | CI excludes 0 |
|---|---|---|---|---|
| MPC_LP vs BC+PPO (150 ep) at 0% | -0.063 | [-0.093, -0.039] | 39 / 4 / 18 | yes |
| MPC_LP vs SelfConsumption at 0% | -0.142 | [-0.188, -0.101] | 46 / 2 / 13 | yes |
| MPC_LP vs BC+PPO (150 ep) at 10% | -0.056 | [-0.083, -0.033] | 35 / 7 / 19 | yes |
| MPC_LP vs SelfConsumption at 10% | -0.137 | [-0.183, -0.094] | 45 / 6 / 10 | yes |
| MPC_LP vs BC+PPO (150 ep) at 25% | -0.036 | [-0.062, -0.012] | 30 / 13 / 18 | yes |
| MPC_LP vs SelfConsumption at 25% | -0.116 | [-0.163, -0.072] | 40 / 11 / 10 | yes |

## Layer B

| Strategy | Noise | Cost €/day | ± over | Opt. gap (EV_SmartPV_dayplan=1) | EV misses (of 54) | Shield interventions (h, 61 days) | Wall-clock s/day |
|---|---|---|---|---|---|---|---|
| MPC_LP + Shield | 0% | 2.448 | - | 0.47 | 0.0 | 9.0 | 0.21 |
| MPC_LP + Shield | 10% | 2.446 ± 0.005 | noise seeds (5) | 0.47 | 0.0 ± 0.0 | 9.0 ± 0.0 | 0.21 |
| MPC_LP + Shield | 25% | 2.461 ± 0.012 | noise seeds (5) | 0.50 | 0.0 ± 0.0 | 9.0 ± 0.0 | 0.21 |
| BC+PPO (Layer B)+Shield | 0% | 2.528 ± 0.018 | model seeds (3) | 0.68 | 0.0 ± 0.0 | 9.7 ± 0.6 | 0.009 |
| BC+PPO (Layer B)+Shield | 10% | 2.534 ± 0.015 | model seeds (3) | 0.69 | 0.0 ± 0.0 | 9.8 ± 0.3 | 0.010 |
| BC+PPO (Layer B)+Shield | 25% | 2.540 ± 0.016 | model seeds (3) | 0.71 | 0.0 ± 0.0 | 9.7 ± 1.0 | 0.010 |
| EV_SmartPV_dayplan (rule, no forecast) | all | 2.651 | - | 1.00 | 0 | - | 0.004 |
| LP optimum (perfect foresight) | - | 2.268 | - | 0.00 | 0 | - | 0.016 |

MPC solver fallbacks (no solution): 0.

**Paired differences per day (61 days)**

| Comparison (strategy - reference) | Mean diff €/day | 95 % CI | Better / worse / equal days | CI excludes 0 |
|---|---|---|---|---|
| MPC_LP vs BC+PPO (Layer B)+Shield at 0% | -0.080 | [-0.116, -0.045] | 47 / 10 / 4 | yes |
| MPC_LP vs EV_SmartPV_dayplan at 0% | -0.202 | [-0.297, -0.116] | 46 / 11 / 4 | yes |
| MPC_LP vs BC+PPO (Layer B)+Shield at 10% | -0.087 | [-0.124, -0.053] | 44 / 9 / 8 | yes |
| MPC_LP vs EV_SmartPV_dayplan at 10% | -0.204 | [-0.300, -0.116] | 44 / 13 / 4 | yes |
| MPC_LP vs BC+PPO (Layer B)+Shield at 25% | -0.079 | [-0.117, -0.043] | 45 / 12 / 4 | yes |
| MPC_LP vs EV_SmartPV_dayplan at 25% | -0.190 | [-0.286, -0.103] | 43 / 16 / 2 | yes |

## Interpretation

- **Who wins:** MPC_LP is cheaper than BC+PPO at every noise level in both layers (Layer A -0.063 / -0.056 / -0.036 €/day at 0 / 10 / 25 %, Layer B with shield -0.080 / -0.087 / -0.079), and every 95 % CI excludes 0. It closes 91 / 88 / 74 % of the rule-to-LP gap in A (BC+PPO 51-52 %) and 53 / 53 / 50 % in B (BC+PPO 29-32 %). It also beats the one-shot LP mode expert (val_unseen61: 0.341 A, 2.483 B+Shield), so re-planning from the real state matters.
- **Noise:** MPC_LP gets worse with noisier forecasts (A 0.315 -> 0.342, B 2.448 -> 2.461), while BC+PPO stays almost flat (A 0.379 / 0.377 / 0.378). In Layer A the margin shrinks from 0.063 to 0.036 €/day at 25 %; larger noise was not tested.
- **Runtime:** MPC_LP needs about 0.17 s/day (A) and 0.21 s/day (B) for 24 MILP solves, about 20x a BC+PPO forward pass (0.007-0.011 s/day). Both are negligible for an hourly controller. EV misses are 0 for both in Layer B, and the shield intervened in 9 hours (MPC_LP) vs 9.7-9.8 hours (BC+PPO) over the 61 days.
- **Caveats:** MPC_LP is given the exact household model (the same physics, tariff and terminal value as the env), while the agent learns from samples. The forecast noise is unbiased and independent per hour; real forecasts have bias and correlated errors. Days are autocorrelated, so the CIs are optimistic. Only val_unseen61 was used; the test split is untouched.
- **Reading:** on this problem, with a known model and exact day-ahead prices, a model-based controller is the stronger baseline. BC+PPO's remaining advantages are speed and needing no optimisation model at runtime.
