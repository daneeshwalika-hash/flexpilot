# Learning curves: PPO vs DQN vs BC+PPO (tariff netzebw_2026_v2)

Curves: SB3 EvalCallback on the 30 fixed callback days of the val split (mean ± std over 3 seeds). **Official results are the val_unseen61 values in the brain** (61 val days the callback never saw); the callback-day numbers are optimistic because the best checkpoint was picked on these days. Layer B curves are **unshielded** (the callback has no shield). BC+PPO: x = PPO fine-tuning steps, step 0 = BC-only policy (Layer B with shield).

## Layer A

Callback days: 30. Strongest rule SelfConsumption: 0.353 €/day, LP optimum: 0.245 €/day, BC-only (step 0): 0.294 €/day.

| Algorithm | Final (curve end), callback days €/day | First step below rule | val_unseen61 (brain) |
|---|---|---|---|
| PPO | 0.363 ± 0.026 | never | 0.444 ± 0.010 |
| DQN | 0.385 ± 0.049 | never | 0.423 ± 0.029 |
| BC+PPO | 0.299 ± 0.008 | 0 (after BC) | 0.375 ± 0.008 |

## Layer B

Callback days: 30. Strongest rule EV_SmartPV_dayplan: 2.193 €/day, LP optimum: 1.948 €/day, BC-only (step 0, with shield): 2.294 €/day.

| Algorithm | Final (curve end), callback days €/day | First step below rule | val_unseen61 (brain) |
|---|---|---|---|
| PPO | 2.300 ± 0.079 (no shield) | never | 2.707 ± 0.019 (no shield) / 2.655 ± 0.031 (+Shield) |
| DQN | 2.746 ± 0.028 (no shield) | never | 3.303 ± 0.061 (no shield) / 2.796 ± 0.033 (+Shield) |
| BC+PPO | 2.338 ± 0.126 (no shield) | never | 2.825 ± 0.043 (no shield) / 2.529 ± 0.016 (+Shield) |

## Shield effect on callback days (Layer B)

Final model (`final_model.zip`), same 30 callback days, mean ± std over 3 seeds. Missed = departures below the EV target (mean over seeds, of the 30-day total).

| Algorithm | Final unshielded €/day | Final shielded €/day | Difference (shield - no shield) | Missed departures (no shield → shield) |
|---|---|---|---|---|
| PPO | 2.296 ± 0.095 | 2.299 ± 0.009 | +0.004 | 4.7 → 0.0 of 24 |
| DQN | 2.761 ± 0.055 | 2.400 ± 0.030 | -0.361 | 7.3 → 0.0 of 24 |
| BC+PPO | 2.259 ± 0.006 | 2.211 ± 0.006 | -0.047 | 5.0 → 0.0 of 24 |

Negative difference = the shield makes the policy cheaper (a missed departure costs about 0.79 €/kWh). Official numbers: val_unseen61 values in the brain (see table above and BRAIN.md).

