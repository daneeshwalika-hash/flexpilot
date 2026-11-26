| Strategy | Net cost €/day | Opt. gap | Better/worse/equal vs SC | Grid-charge kWh/day |
|---|---:|---:|---:|---:|
| SelfConsumption | 0.454 ± 1.546 | 1.00 | 0/0/91 | 0.00 |
| PPO 500k (existing) | 0.461 ± 1.494 | 1.04 | 16/43/32 | 0.00 |
| Mode expert (LP -> modes) | 0.320 ± 1.357 | 0.24 | 65/12/14 | 1.07 |
| BC-only | 0.405 ± 1.457 | 0.72 | 67/8/16 | 0.44 |
| BC+PPO (3 seeds, mean ± std) | 0.377 ± 0.012 | 0.57 ± 0.07 | 67.0/4.3/19.7 | 0.31 ± 0.16 |
| LP optimum | 0.277 ± 1.352 | 0.00 | 75/0/16 | 0.95 |

Val split, 91 days, start SoC 0.5, deterministic policies. Net cost = bill + wear - terminal value. Single-policy rows: ± = std over the 91 days; multi-seed rows: ± = std over seeds. Opt. gap = (strategy - LP) / (SelfConsumption - LP).
