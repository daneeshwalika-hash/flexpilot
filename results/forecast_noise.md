# Forecast-noise robustness (val_unseen61, tariff netzebw_2026_v2)

Evaluation only. Noise = std of multiplicative Gaussian noise on the FUTURE PV and load values in the observation (prices exact, "now" exact). All agents were trained with 10% noise. Levels > 0: mean over noise seeds 0-4 per day (the env reset seed); ± is the std over model seeds (3 per agent). Rules use no forecast (measured PV/load now, exact day-ahead prices), so they are identical at every level; the LP has perfect foresight. Layer B agents run behind the EV safety shield. Gap = (cost - LP) / (strongest rule - LP). Paired CI: per-day bootstrap, 10,000 resamples, seed 0.

## Layer A

| Strategy | Noise | Cost €/day (mean ± std over model seeds) | Opt. gap (SelfConsumption=1) |
|---|---|---|---|
| BC+PPO (150 ep) | 0% | 0.379 ± 0.008 | 0.49 |
| BC+PPO (150 ep) | 10% | 0.377 ± 0.008 | 0.48 |
| BC+PPO (150 ep) | 25% | 0.378 ± 0.009 | 0.49 |
| PPO 500k ent_coef=0 | 0% | 0.444 ± 0.011 | 0.91 |
| PPO 500k ent_coef=0 | 10% | 0.444 ± 0.011 | 0.91 |
| PPO 500k ent_coef=0 | 25% | 0.444 ± 0.011 | 0.91 |
| DQN 500k | 0% | 0.423 ± 0.030 | 0.78 |
| DQN 500k | 10% | 0.424 ± 0.029 | 0.79 |
| DQN 500k | 25% | 0.425 ± 0.029 | 0.79 |
| SelfConsumption (no forecast used) | all | 0.458 | 1.00 |
| PriceThreshold (no forecast used) | all | 0.770 | 3.00 |
| LP optimum (perfect foresight) | all | 0.302 | 0.00 |

**(a) Same agent, noise vs no noise**

| Comparison (agent - reference) | Mean diff €/day | 95 % CI | Better / worse / equal days | CI excludes 0 |
|---|---|---|---|---|
| BC+PPO (150 ep): 10% vs 0 % | -0.002 | [-0.007, +0.002] | 8 / 9 / 44 | no |
| BC+PPO (150 ep): 25% vs 0 % | -0.001 | [-0.007, +0.005] | 12 / 18 / 31 | no |
| PPO 500k ent_coef=0: 10% vs 0 % | +0.000 | [-0.000, +0.001] | 2 / 1 / 58 | no |
| PPO 500k ent_coef=0: 25% vs 0 % | -0.000 | [-0.001, +0.001] | 2 / 1 / 58 | no |
| DQN 500k: 10% vs 0 % | +0.001 | [-0.000, +0.003] | 5 / 9 / 47 | no |
| DQN 500k: 25% vs 0 % | +0.002 | [-0.001, +0.004] | 14 / 20 / 27 | no |

**(b) Best agent vs strongest rule**

| Comparison (agent - reference) | Mean diff €/day | 95 % CI | Better / worse / equal days | CI excludes 0 |
|---|---|---|---|---|
| BC+PPO (150 ep) vs SelfConsumption at 0% | -0.079 | [-0.108, -0.053] | 42 / 8 / 11 | yes |
| BC+PPO (150 ep) vs SelfConsumption at 10% | -0.081 | [-0.112, -0.053] | 42 / 8 / 11 | yes |
| BC+PPO (150 ep) vs SelfConsumption at 25% | -0.080 | [-0.111, -0.051] | 40 / 11 / 10 | yes |

## Layer B

| Strategy | Noise | Cost €/day (mean ± std over model seeds) | Opt. gap (EV_SmartPV_dayplan=1) | EV misses (of 54) |
|---|---|---|---|---|
| BC+PPO (Layer B)+Shield | 0% | 2.528 ± 0.018 | 0.68 | 0.0 ± 0.0 |
| BC+PPO (Layer B)+Shield | 10% | 2.534 ± 0.015 | 0.69 | 0.0 ± 0.0 |
| BC+PPO (Layer B)+Shield | 25% | 2.540 ± 0.016 | 0.71 | 0.0 ± 0.0 |
| PPO 500k (Layer B)+Shield | 0% | 2.656 ± 0.030 | 1.01 | 0.0 ± 0.0 |
| PPO 500k (Layer B)+Shield | 10% | 2.655 ± 0.030 | 1.01 | 0.0 ± 0.0 |
| PPO 500k (Layer B)+Shield | 25% | 2.657 ± 0.031 | 1.02 | 0.0 ± 0.0 |
| DQN 500k (Layer B)+Shield | 0% | 2.795 ± 0.038 | 1.38 | 0.0 ± 0.0 |
| DQN 500k (Layer B)+Shield | 10% | 2.793 ± 0.031 | 1.37 | 0.0 ± 0.0 |
| DQN 500k (Layer B)+Shield | 25% | 2.796 ± 0.024 | 1.38 | 0.0 ± 0.0 |
| EV_SmartPV_dayplan (no forecast used) | all | 2.651 | 1.00 | 0.0 |
| LP optimum (perfect foresight) | all | 2.268 | 0.00 | 0.0 |

**(a) Same agent, noise vs no noise**

| Comparison (agent - reference) | Mean diff €/day | 95 % CI | Better / worse / equal days | CI excludes 0 |
|---|---|---|---|---|
| BC+PPO (Layer B)+Shield: 10% vs 0 % | +0.006 | [+0.001, +0.010] | 10 / 17 / 34 | yes |
| BC+PPO (Layer B)+Shield: 25% vs 0 % | +0.012 | [+0.005, +0.020] | 9 / 26 / 26 | yes |
| PPO 500k (Layer B)+Shield: 10% vs 0 % | -0.000 | [-0.002, +0.001] | 5 / 7 / 49 | no |
| PPO 500k (Layer B)+Shield: 25% vs 0 % | +0.001 | [-0.002, +0.004] | 10 / 16 / 35 | no |
| DQN 500k (Layer B)+Shield: 10% vs 0 % | -0.002 | [-0.008, +0.004] | 21 / 9 / 31 | no |
| DQN 500k (Layer B)+Shield: 25% vs 0 % | +0.001 | [-0.007, +0.010] | 25 / 20 / 16 | no |

**(b) Best agent vs strongest rule**

| Comparison (agent - reference) | Mean diff €/day | 95 % CI | Better / worse / equal days | CI excludes 0 |
|---|---|---|---|---|
| BC+PPO (Layer B)+Shield vs EV_SmartPV_dayplan at 0% | -0.123 | [-0.203, -0.048] | 38 / 18 / 5 | yes |
| BC+PPO (Layer B)+Shield vs EV_SmartPV_dayplan at 10% | -0.117 | [-0.195, -0.043] | 39 / 19 / 3 | yes |
| BC+PPO (Layer B)+Shield vs EV_SmartPV_dayplan at 25% | -0.111 | [-0.187, -0.039] | 39 / 19 / 3 | yes |

## Interpretation

- Forecast noise of 10 % (the training level) and 25 % barely matters: all agents move by at most 0.012 €/day (< 0.5 %), and the ranking and the win over the strongest rule are unchanged at every level (Layer A BC+PPO -0.08 €/day vs SelfConsumption, Layer B -0.11 to -0.12 vs EV_SmartPV_dayplan, all CIs exclude 0).
- Only Layer B BC+PPO+Shield shows a statistically detectable degradation (+0.006 at 10 %, +0.012 at 25 %), but it is tiny; the CIs are optimistic because days are autocorrelated. Plain PPO and DQN are flat, which suggests they hardly use the PV/load forecast at all.
- No agent was trained at 0 % or 25 %, so this tests robustness to a noisier forecast than seen in training only up to 2.5x; the policies rely mainly on the exact prices and the current state. The result says nothing about systematic forecast bias (noise here is unbiased and independent per hour).
- Rules read measured values and exact day-ahead prices, so they are unaffected by construction; EV misses stay at 0 of 54 because the shield uses the true EV state.
- Note: the official 0.375 / 2.529 were measured at 10 % noise with reset seed 0; with no noise BC+PPO is 0.379 (A) and 2.528 (B), with 5 noise seeds at 10 % 0.377 and 2.534.
