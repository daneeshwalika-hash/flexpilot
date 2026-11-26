| Strategy | val91 €/day | val_unseen61 €/day | Opt. gap (val91) | Better/worse/equal vs SC (val91) | Grid-charge kWh/day (val91) |
|---|---:|---:|---:|---:|---:|
| SelfConsumption | 0.454 ± 1.546 | 0.492 ± 1.669 | 1.00 | 0/0/91 | 0.00 |
| PPO ent0 (3 seeds) | 0.450 ± 0.009 | 0.489 ± 0.008 | 0.98 ± 0.05 | 16.0/28.3/46.7 | 0.00 ± 0.00 |
| Mode expert | 0.320 ± 1.357 | 0.342 ± 1.473 | 0.24 | 65/12/14 | 1.07 |
| BC-only (30 ep) | 0.405 ± 1.457 | 0.438 ± 1.580 | 0.72 | 67/8/16 | 0.44 |
| BC+PPO (30 ep) | 0.377 ± 0.012 | 0.410 ± 0.013 | 0.57 ± 0.07 | 67.0/4.3/19.7 | 0.31 ± 0.16 |
| BC-only (150 ep) | 0.403 ± 1.426 | 0.438 ± 1.555 | 0.71 | 54/24/13 | 0.69 |
| BC+PPO (150 ep) | 0.370 ± 0.012 | 0.406 ± 0.014 | 0.53 ± 0.07 | 57.7/14.0/19.3 | 0.55 ± 0.05 |
| LP optimum | 0.277 ± 1.352 | 0.299 ± 1.471 | 0.00 | 75/0/16 | 0.95 |

Net cost = bill + wear - terminal value, start SoC 0.5, deterministic policies. val91 = all 91 val days; val_unseen61 = the 61 val days NOT used by the EvalCallback for checkpoint selection. ± is the std over seeds for multi-seed rows (PPO ent0, BC+PPO) and over days for single policies. Opt. gap = (strategy - LP) / (SelfConsumption - LP).
