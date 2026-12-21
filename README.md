# FlexPilot

*Portfolio project - written for hiring managers, recruiters and engineers reviewing it.*

Project page: https://daneeshwalika-hash.github.io/flexpilot/

FlexPilot is a reinforcement-learning (RL) agent that decides every hour how a German household with a 10 kWp PV
system charges and discharges its 10 kWh home battery (Layer A) and, in Layer B, also when it charges its electric car
(EV, 60 kWh, 11 kW wallbox). The goal is the lowest net electricity cost under dynamic day-ahead prices (DE-LU) and the
time-variable grid fees of §14a EnWG Modul 3 (zeitvariable Netzentgelte), using the official Netze BW 2026 tariff
(Netze BW "Netzentgelte Strom 2026", Version 1.2, Stand 12.12.2025, p. 7: NT 3.03 / ST 7.57 / HT 11.06 ct/kWh net).
Course project for alfatraining module 734 "Reinforcement Learning"; everything runs on CPU.

## Screenshots

<table>
<tr>
<td width="50%"><img src="docs/images/viewer_layer_a.png" alt="Live viewer, Layer A, 25.11.2025" width="100%"><br><sub>Live viewer, Layer A, Tuesday 25.11.2025 (validation split): BC+PPO, seed 0 vs SelfConsumption after the full day; savings shown: +0.66 € net cost. Day selected for illustration (the first day, by price spread, with non-zero savings); not representative. Overall results over 322 test days are in the Results section.</sub></td>
<td width="50%"><img src="docs/images/viewer_layer_b.png" alt="Live viewer, Layer B, 07.12.2025" width="100%"><br><sub>Live viewer, Layer B, Sunday 07.12.2025 (validation split): BC+PPO, seed 0 with EV safety shield vs EV_SmartPV_dayplan after the full day; savings shown: +0.20 € net cost; 🛡 in the SoC chart marks the hour (11:00) in which the shield forced fast charging. Day selected for illustration (the first day, by price spread, with positive savings and the shield active); not representative. Overall results over 322 test days are in the Results section.</sub></td>
</tr>
</table>

<table>
<tr>
<td width="50%"><img src="results/figures/final_test_layer_a.png" alt="Final test Layer A" width="100%"><br><sub>Layer A, final test 2026 (322 days): net cost €/day per strategy; error bars = std over 3 training seeds, circles = val_unseen61 values.</sub></td>
<td width="50%"><img src="results/figures/final_test_layer_b.png" alt="Final test Layer B" width="100%"><br><sub>Layer B, final test 2026 (322 days): learned agents and MPC_LP behind the EV safety shield; circles = val_unseen61 values.</sub></td>
</tr>
<tr>
<td width="50%"><img src="results/figures/final_test_paired.png" alt="Paired differences" width="100%"><br><sub>Final test: paired per-day differences with 95 % bootstrap CI (BC+PPO vs strongest rule, MPC_LP vs BC+PPO).</sub></td>
<td width="50%"><img src="results/figures/learning_curves_layer_a.png" alt="Learning curves Layer A" width="100%"><br><sub>Layer A training curves on the 30 EvalCallback days (mean ± std over 3 seeds); BC+PPO starts below the rule right after behaviour cloning.</sub></td>
</tr>
<tr>
<td width="50%"><img src="results/figures/learning_curves_layer_b.png" alt="Learning curves Layer B" width="100%"><br><sub>Layer B training curves without shield on the 30 EvalCallback days (mean ± std over 3 seeds); diamonds = final models with shield.</sub></td>
<td width="50%"><img src="results/figures/mpc_layer_a.png" alt="MPC vs BC+PPO Layer A" width="100%"><br><sub>Layer A, val_unseen61: MPC_LP vs BC+PPO at 0 / 10 / 25 % forecast noise; MPC_LP is cheaper but degrades with noise, BC+PPO stays flat.</sub></td>
</tr>
<tr>
<td width="50%"><img src="results/figures/mpc_layer_b.png" alt="MPC vs BC+PPO Layer B" width="100%"><br><sub>Layer B, val_unseen61: MPC_LP + shield vs BC+PPO + shield at 0 / 10 / 25 % forecast noise; MPC_LP is cheaper at every level.</sub></td>
<td width="50%"><img src="results/figures/forecast_noise_layer_a.png" alt="Forecast noise Layer A" width="100%"><br><sub>Layer A, val_unseen61: BC+PPO, PPO and DQN at 0 / 10 / 25 % forecast noise; all three stay almost flat, the rules use no forecast.</sub></td>
</tr>
<tr>
<td width="50%"><img src="results/figures/forecast_noise_layer_b.png" alt="Forecast noise Layer B" width="100%"><br><sub>Layer B, val_unseen61: shielded agents at 0 / 10 / 25 % forecast noise; only BC+PPO is cheaper than the rule EV_SmartPV_dayplan.</sub></td>
<td></td>
</tr>
</table>

## Results (final test, run once)

Test split: 2026-01-01 to 2026-11-20, **322 days**, evaluated **once** with `scripts/final_test.py --final`
(tariff netzebw_2026_v2, forecast noise 10 %, reset seed 0, start SoC 0.5). The reference rule was fixed before the
run: SelfConsumption (Layer A) and EV_SmartPV_dayplan (Layer B). Net cost = bill + battery wear (+ EV shortfall
penalty) − terminal value of the stored energy; lower is better. €/year = €/day × 365. Optimality gap =
(strategy − LP) / (rule − LP): LP optimum = 0, reference rule = 1. Learned agents: mean ± std over 3 training seeds.
Full report: [results/final_test.md](results/final_test.md).

**Layer A: home battery.** Net costs are negative on average (feed-in income from PV), so the savings in €/year are the
headline number; savings in % are only secondary.

| Strategy | €/day | €/year | Saved vs SelfConsumption €/year | (%) | Opt. gap |
|---|---|---|---|---|---|
| LP optimum (perfect foresight, upper bound) | −1.013 | −370 | +66 | +21.6 % | 0.00 |
| MPC_LP (rolling LP, noisy forecasts) | −0.978 | −357 | +53 | +17.3 % | 0.20 |
| **BC+PPO (best learned agent)** | **−0.967 ± 0.002** | **−353** | **+49** | +16.0 % | **0.26** |
| DQN | −0.921 ± 0.022 | −336 | +32 | +10.5 % | 0.51 |
| PPO | −0.920 ± 0.024 | −336 | +32 | +10.4 % | 0.52 |
| SelfConsumption (strongest rule) | −0.833 | −304 | 0 | 0 % | 1.00 |
| PriceThreshold | −0.598 | −218 | −86 | −28.3 % | 2.31 |
| Idle (no battery) | 0.447 | 163 | −467 | −153.7 % | 8.11 |

**Layer B: battery + EV.** Learned agents and MPC_LP run behind the EV safety shield. EV misses = departures below the
target SoC (of 282 departures).

| Strategy | €/day | €/year | Saved vs EV_SmartPV_dayplan €/year | (%) | Opt. gap | EV misses |
|---|---|---|---|---|---|---|
| LP optimum (perfect foresight, upper bound) | 0.993 | 362 | +290 | +44.5 % | 0.00 | 0 |
| MPC_LP + shield | 1.440 | 526 | +127 | +19.5 % | 0.56 | 0 |
| **BC+PPO + shield (best learned agent)** | **1.544 ± 0.022** | **564** | **+89** | +13.6 % | **0.69** | **0** |
| PPO + shield | 1.670 ± 0.084 | 610 | +43 | +6.6 % | 0.85 | 0 |
| EV_SmartPV_dayplan (strongest rule) | 1.788 | 653 | 0 | 0 % | 1.00 | 9 |
| DQN + shield | 1.852 ± 0.092 | 676 | −23 | −3.6 % | 1.08 | 0 |
| EV_PVFirst | 1.921 | 701 | −49 | −7.4 % | 1.17 | 0 |
| EV_SmartCheapest | 2.027 | 740 | −87 | −13.4 % | 1.30 | 0 |
| EV_SmartPV | 2.827 | 1032 | −379 | −58.1 % | 2.31 | 9 |
| EV_Immediate | 4.098 | 1496 | −843 | −129.2 % | 3.91 | 0 |
| Idle (EV_Immediate, no battery) | 5.378 | 1963 | −1310 | −200.8 % | 5.52 | 0 |

**Paired per-day differences** (322 days, 95 % percentile bootstrap CI, 10,000 resamples; < 0 = first is cheaper):

| Comparison | Layer A €/day | Layer B €/day |
|---|---|---|
| BC+PPO − strongest rule | **−0.133** [−0.155, −0.112], significant | **−0.244** [−0.343, −0.152], significant |
| MPC_LP − BC+PPO | −0.011 [−0.025, +0.002], not significant | **−0.104** [−0.133, −0.075], significant |

**Validation (val_unseen61, Oct–Dec 2025, used for model selection) for comparison:** BC+PPO − rule −0.081
[−0.112, −0.053] (A) and −0.117 [−0.195, −0.043] (B); MPC_LP − BC+PPO −0.056 [−0.083, −0.033] (A) and −0.087
[−0.124, −0.053] (B); optimality gap of BC+PPO 0.47 (A) and 0.68 (B). On the test year BC+PPO kept its significant win
over the rule in both layers, with larger absolute savings; MPC_LP's lead in Layer A shrank and is no longer significant.

## Limits (read before quoting the numbers)

- **MPC_LP is the stronger controller.** The rolling-horizon LP with noisy forecasts beats BC+PPO significantly in
  Layer B; in Layer A it is ahead too, but not significantly. FlexPilot does **not** beat MPC. BC+PPO is the best
  *learned* agent (better than plain PPO, DQN and every rule); its advantage over MPC_LP is speed (no optimisation at
  runtime) and no need for a household model. MPC_LP was played with one noise draw (seed 0) on the test split; on
  validation it was averaged over 5 noise seeds.
- **Small absolute effect in Layer A:** +49 €/year vs SelfConsumption. On 154 of 322 days BC+PPO and SelfConsumption
  cost exactly the same (battery filled by PV, nothing to optimise).
- **EV safety:** the shield guarantees the departure target (0 misses for all shielded agents); the strongest EV rule
  has no shield and missed 9 of 282 departures.
- **Statistics:** days are autocorrelated, so the bootstrap CIs are slightly optimistic. The test period ends on
  2026-11-20; €/year is the 322-day mean × 365, not a measured calendar year.
- **Modelling assumptions:** supplier margin 2.5 ct/kWh (net, assumption); 2026 levies and the 2026 Netze BW tariff are
  applied to all years of the data (2024–2026); EV shortfall penalty 0.79 €/kWh (public fast-charging replacement);
  synthetic EV schedule (random trips, deterministic per date); base load from the BDEW H0 standard load profile
  (Standardlastprofil), not a measured household; PV from Open-Meteo irradiance; hourly resolution.

## Method

1. **MDP** (custom Gymnasium env `FlexHomeEnv`): one episode = one day, 24 hourly steps; observation = SoC, 24 h of known prices, §14a window, noisy PV/load forecasts (+6 h), time features (Layer B adds 5 EV values); action = 5 battery modes (Layer B × 3 EV modes); reward = −cost − wear, plus an asymmetric terminal value.
2. **Data:** day-ahead prices DE-LU (Energy-Charts, fallback SMARD), Open-Meteo weather for PV, BDEW H0 load; train 2024-01-01–2025-09-30, validation 2025-10-01–2025-12-31 (30 days for the EvalCallback, 61 unseen days for model selection), test 2026.
3. **LP optimum:** PuLP + HiGHS with perfect foresight; the upper bound for every strategy.
4. **Behaviour cloning + PPO:** the LP plan is mapped to the discrete modes (mode expert), a policy is pre-trained on it by supervised learning (behaviour cloning, up to 150 epochs with early stopping) and then fine-tuned with PPO (Stable-Baselines3, 3 seeds).
5. **EV safety shield:** forces fast charging when the departure target would otherwise become unreachable; wraps any policy at evaluation time.
6. **Baselines:** rules (Idle, SelfConsumption, PriceThreshold, five EV rules), LP optimum, and MPC_LP (hourly re-planned LP with noisy PV/load forecasts and exact prices).
7. **Learned comparison:** plain PPO and DQN (500k steps, 3 seeds each) and an own tabular Q-learning agent (validation only, not part of the final test).
8. **Evaluation:** net cost per day, optimality gap, paired per-day bootstrap CIs; every run is logged append-only in `brain/runs.jsonl`.

<details>
<summary>Full MDP, reward, tariff and baseline specification</summary>

#### MDP (FlexHomeEnv-v0, Layer A: home battery)

One episode = one local day, 24 hourly steps from 00:00 (Europe/Berlin).

- **State (observation, 47 values):** what a real home energy system knows at the start of the hour.
  Day-ahead prices are published at ~13:00 for the whole next day, so the price block is **known, without noise**;
  only the PV and load look-ahead are forecasts with noise (Prognosefehler, `forecast_noise`, default σ = 10 %).

  | Index | Size | Content | Scaling |
  |---:|---:|---|---|
  | 0 | 1 | SoC (Ladezustand) | 0..1 |
  | 1–24 | 24 | gross buy price now, +1 h … +23 h (known; hours past midnight from the next day) | ÷ 0.5 €/kWh |
  | 25–27 | 3 | §14a Modul 3 window one-hot now: low NT / standard ST / high HT (ST in quarters where Modul 3 is not active; with the Netze BW 2026 config all four are active) | 0/1 |
  | 28–34 | 7 | PV now, +1 h … +6 h (future values noisy) | ÷ kWp |
  | 35–41 | 7 | base load now, +1 h … +6 h (future values noisy) | ÷ 5 kW |
  | 42–43 | 2 | hour of day sin, cos | −1..1 |
  | 44–45 | 2 | weekday sin, cos | −1..1 |
  | 46 | 1 | delta_soc = SoC now − SoC at the episode start, always last (makes the terminal value observable) | −1..1 |

  All entries are clipped to ±3. Index constants: `OBS_PRICE`, `OBS_WINDOW`, … in `flex_home_env.py`.
- **Action = operating mode (Betriebsmodus), `Discrete(5)`:**

  | # | Mode | What the battery does this hour |
  |---|------|---------------------------------|
  | 0 | HOLD | nothing |
  | 1 | AUTO (self-consumption, Eigenverbrauch) | charges the PV surplus, discharges exactly the house deficit |
  | 2 | SAVE_PV | charges the PV surplus, never discharges |
  | 3 | GRID_HALF | charges max(2.5 kWh, PV surplus) from PV/grid (≤ max power); house deficit from the grid |
  | 4 | GRID_FULL | the same with 5 kWh |

  No mode ever discharges battery energy into the grid. A safety layer clips every request to the SoC
  limits (10–95 %) and the 5 kW power limit and reports `clipped`; `info["mode"]` names the mode.
- **Reward per hour:** −(buy price × import − feed-in price × export) − wear cost × |stored-energy change|.
  Buy price (gross) = 1.19 VAT × (day-ahead + levies 6.662 ct + supplier margin 2.5 ct (assumption) + §14a grid fee);
  levies = Stromsteuer 2.05 + Konzessionsabgabe 1.666 + Aufschlag besondere Netznutzung 1.559 + KWKG 0.446 +
  Offshore 0.941 ct/kWh (BDEW Strompreisanalyse 2026; modelling assumption: 2026 levies for all years). VAT also
  applies at negative day-ahead prices. Feed-in 7.86 ct/kWh without VAT (§12(3) UStG). Grid fee = Netze BW
  §14a Modul 3 2026 (net; Netze BW "Netzentgelte Strom 2026", Version 1.2, Stand 12.12.2025, p. 7): NT 10–14 h
  3.03 ct, HT 17–22 h 11.06 ct, ST otherwise (00–10, 14–17, 22–24 h) 7.57 ct per kWh, active in all four
  quarters (`tariff_version: netzebw_2026_v2`; `active_quarters` stays configurable). Not modelled: Modul 3 needs
  Modul 1 (flat 80 € gross/year + Stabilitätsprämie), a yearly constant without hourly effect. Modelling assumption: the 2026 fees and windows are
  applied to all years of the data (2024–2026). No feed-in tariff at negative day-ahead prices (§51 EEG,
  Solarspitzengesetz).
- **Terminal value (last step), asymmetric:** with ΔE = stored energy at the end − at the start and
  η = √(round-trip efficiency):
  - ΔE > 0: reward += ΔE · η · p_min (the day's lowest buy price)
  - ΔE < 0: reward −= |ΔE| / η · p_mean (the day's mean buy price)

  A surplus is worth only what the energy would cost at the cheapest hour; a deficit costs rebuying it at
  a typical price. So buying energy just to hold it, or emptying the battery before midnight, never pays.
- **Net cost** of a day = −(episode return) = bill + wear − terminal value. All strategies are compared on it.

#### Baselines

- **Idle:** always HOLD (= household without battery).
- **SelfConsumption:** always AUTO.
- **PriceThreshold ("smart price rule"):** GRID_FULL in hours whose buy price ≤ the day's 25 % quantile and
  where q75 × round-trip efficiency − price > 2 × wear cost; otherwise AUTO. Uses only day-ahead prices,
  which are known since ~13:00 the day before.
- **LP optimum (perfect foresight):** PuLP + HiGHS, continuous battery energy, same physics, prices, wear and
  terminal value; no battery export (like the modes). An upper bound that cannot be reached in reality.

Run `uv run python scripts/evaluate_baselines.py --split val` → `results/tables/baselines_val.csv`.

</details>

## How to reproduce

Requirements: Linux or WSL (Ubuntu), [uv](https://docs.astral.sh/uv/), Python 3.12, CPU only (CPU build of PyTorch).

```bash
uv sync                                                     # environment from uv.lock
uv run python scripts/download_data.py --end 2026-11-20    # public data (Energy-Charts/SMARD, Open-Meteo, BDEW H0), no API key
uv run ruff check && uv run pytest                          # lint and tests

# Training (CPU). Trained model weights are NOT in the repository (results/models/ is git-ignored).
uv run python scripts/train_bc_ppo.py --config configs/bc_ppo_e150.yaml --stage expert     # then --stage bc, --stage finetune
uv run python scripts/train_bc_ppo.py --config configs/bc_ppo_layer_b.yaml --stage expert  # then bc, finetune, plain_ppo
uv run python scripts/train_ppo.py --seed 42 --total-timesteps 500000                      # plain PPO, Layer A (seeds 42-44)
uv run python scripts/train_dqn.py --layer A --stage train --seed 0                        # DQN (seeds 0-2; Layer B: --layer B)

# Evaluation on validation
uv run python scripts/evaluate_baselines.py --split val    # Layer A rules + LP
uv run python scripts/evaluate_layer_b.py                  # Layer B rules + LP
uv run python scripts/mpc_eval.py                          # MPC_LP vs BC+PPO
uv run python scripts/final_test.py --dry-run              # final-test pipeline on 3 validation days, records nothing

# Live viewer: http://localhost:8502 (TensorBoard: uv run tensorboard --logdir results/runs)
uv run streamlit run app/live_sim.py
```

The final test (`scripts/final_test.py --final`) **was run once** on 2026-12-19 and is not repeated: the script refuses
to run again when final test records exist. Shortcuts for the Ubuntu terminal (`fpdash`, `fpstop`, `fprestart`,
`fpcode`, `fpclaude`) are in `scripts/dev_shortcuts.sh`.

## Project structure

```
flexpilot/
├── app/             Streamlit live viewer (live_sim.py) and results dashboard
├── brain/           project memory: runs.jsonl (every evaluation, append-only), BRAIN.md (leaderboard), lessons.md
├── configs/         household configs (Layer A, Layer B) and BC+PPO training configs
├── data/            raw/ and processed/ (git-ignored), sample/ (small committed sample for CI)
├── results/         final_test.md and other reports, figures/ (models/ and runs/ are git-ignored)
├── scripts/         data download, training, evaluation, final_test.py, dev_shortcuts.sh
├── src/flexpilot/   env/, agents/, baselines/, data/, eval/, analysis/, brain.py
└── tests/           pytest suite
```

**Tests and CI:** GitHub Actions (`.github/workflows/tests.yml`) runs `uv run ruff check` and `uv run pytest` on every
push; tests that need the git-ignored full data or trained models are skipped there. Locally all 207 tests pass.

## Next steps

- **Layer C:** add the heat pump (thermal storage of the building) to the action space.
- **Home Assistant integration:** run the trained policy as a controller with live prices and forecasts.
- **Real devices:** connect inverter, battery and wallbox and test the shielded agent on real hardware.
- **15-minute resolution:** the day-ahead market trades 15-minute products since 2025-10-01; move the env from hourly steps to 15 minutes.

## License

**License: PolyForm Strict 1.0.0** - source available; noncommercial use only, no redistribution or modification. Trained model weights are not included. Recruiters and employers may view, run and evaluate the project to assess the author's skills in a hiring process (additional permission in [LICENSE](LICENSE)).
