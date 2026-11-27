| Strategy | val91 €/day | val_unseen61 €/day | Opt. gap (val91) | Better/worse/equal vs SC (val91) | Grid-charge kWh/day (val91) |
|---|---:|---:|---:|---:|---:|
| SelfConsumption | 0.423 ± 1.508 | 0.458 ± 1.625 | 1.00 | 0/0/91 | 0.00 |
| PPO ent0 (3 seeds) | 0.412 ± 0.008 | 0.444 ± 0.010 | 0.92 ± 0.06 | 17.7/8.7/64.7 | 0.00 ± 0.00 |
| Mode expert | 2.459 ± 2.467 | 2.577 ± 2.531 | 0.15 | 85/5/1 | 1.12 |
| BC-only (30 ep) | 0.405 ± 1.457 | 0.438 ± 1.580 | 0.72 | 67/8/16 | 0.44 |
| BC+PPO (30 ep) | 0.377 ± 0.012 | 0.410 ± 0.013 | 0.57 ± 0.07 | 67.0/4.3/19.7 | 0.31 ± 0.16 |
| BC-only (150 ep) | 0.360 ± 1.424 | 0.392 ± 1.547 | 0.55 | 57/18/16 | 0.75 |
| BC+PPO (150 ep) | 0.346 ± 0.005 | 0.375 ± 0.008 | 0.45 ± 0.04 | 60.7/12.7/17.7 | 0.72 ± 0.13 |
| LP optimum | 0.283 ± 1.367 | 0.302 ± 1.480 | 0.00 | 72/0/19 | 0.77 |

Net cost = bill + wear - terminal value, start SoC 0.5, deterministic policies. val91 = all 91 val days; val_unseen61 = the 61 val days NOT used by the EvalCallback for checkpoint selection. ± is the std over seeds for multi-seed rows (PPO ent0, BC+PPO) and over days for single policies. Opt. gap = (strategy - LP) / (SelfConsumption - LP).
