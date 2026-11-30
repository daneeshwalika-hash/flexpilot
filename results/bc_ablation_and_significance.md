# BC-only ablation and paired significance (val_unseen61, tariff netzebw_2026_v2)

Evaluation only; models are the saved `best_model.zip` files. BC-only is one saved model per layer (its ± is over days); BC+PPO has 3 fine-tuning seeds (± over seeds). Layer B rows are with the EV safety shield.

## BC-only vs BC+PPO

| Layer | Strategy | Net cost €/day (val_unseen61) | Seeds |
|---|---|---|---|
| A | BC_only_e150 (1 model) | 0.392 ± 1.547 (days) | 1 |
| A | BC+PPO (150 ep) | 0.375 ± 0.008 (seeds) | 3 |
| B | BC_only_layer_b_shield (1 model) | 2.638 ± 2.444 (days) | 1 |
| B | BC+PPO (Layer B)+Shield | 2.529 ± 0.016 (seeds) | 3 |

## Paired differences per day (61 days; BC+PPO = mean over its 3 seeds per day)

Difference = agent - reference in €/day (negative = agent cheaper). 95 % percentile bootstrap CI of the mean over days (10,000 resamples, seed 0). Better/worse/equal: |diff| < 0.005 €/day counts as equal. Days are not independent (weather and price regimes cluster), so the CI is optimistic.

| Layer | Comparison (agent vs reference) | Mean diff €/day | 95 % CI | Better / worse / equal days | CI excludes 0 |
|---|---|---|---|---|---|
| A | BC+PPO vs SelfConsumption | -0.083 | [-0.114, -0.055] | 42 / 7 / 12 | yes |
| A | BC-only vs SelfConsumption | -0.066 | [-0.100, -0.034] | 37 / 12 / 12 | yes |
| A | BC+PPO vs BC-only | -0.018 | [-0.043, +0.000] | 18 / 19 / 24 | no |
| B | BC+PPO + Shield vs EV_SmartPV_dayplan | -0.122 | [-0.201, -0.048] | 38 / 19 / 4 | yes |
| B | BC-only + Shield vs EV_SmartPV_dayplan | -0.013 | [-0.104, +0.075] | 30 / 27 / 4 | no |
| B | BC+PPO + Shield vs BC-only + Shield | -0.109 | [-0.163, -0.061] | 41 / 10 / 10 | yes |
