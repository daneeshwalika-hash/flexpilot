# FlexPilot

A reinforcement-learning agent decides every hour how a German household charges or discharges its home
battery (Layer A), later also the EV (Layer B) and heat pump (Layer C), to minimise electricity cost under
dynamic day-ahead prices and §14a EnWG time-variable grid fees.

## MDP (FlexHomeEnv-v0, Layer A: home battery)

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

## Baselines

- **Idle:** always HOLD (= household without battery).
- **SelfConsumption:** always AUTO.
- **PriceThreshold ("smart price rule"):** GRID_FULL in hours whose buy price ≤ the day's 25 % quantile and
  where q75 × round-trip efficiency − price > 2 × wear cost; otherwise AUTO. Uses only day-ahead prices,
  which are known since ~13:00 the day before.
- **LP optimum (perfect foresight):** PuLP + HiGHS, continuous battery energy, same physics, prices, wear and
  terminal value; no battery export (like the modes). An upper bound that cannot be reached in reality.

Run `uv run python scripts/evaluate_baselines.py --split val` → `results/tables/baselines_val.csv`.

## Methods

Custom Gymnasium env, PPO/DQN (Stable-Baselines3), own tabular Q-learning, the rule baselines and the LP
optimum. Everything runs on CPU. Live viewer: `uv run streamlit run app/live_sim.py` → http://localhost:8502.

## Development

Shortcuts for the Ubuntu terminal: `source scripts/dev_shortcuts.sh` (or source it from `~/.bashrc`).

| Command | What it does |
|---|---|
| `fpdash` | start the live viewer (http://localhost:8502) and TensorBoard (http://localhost:6006) in the background and open them |
| `fpstop` / `fprestart` | stop them / restart them (needed after code changes) |
| `fpcode` / `fpclaude` | open VS Code / Claude Code in the project |

Logs: `/tmp/fp_streamlit.log`, `/tmp/fp_tensorboard.log`.

## Status

Work in progress (course project, alfatraining Modul 734).
