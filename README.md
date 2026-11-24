# FlexPilot

A reinforcement-learning agent decides every hour how a German household charges or discharges its home
battery (Layer A), later also the EV (Layer B) and heat pump (Layer C), to minimise electricity cost under
dynamic day-ahead prices and §14a EnWG time-variable grid fees.

## MDP idea

- **State:** hour of day, battery SoC, current price and grid-fee window, PV and load forecast.
- **Action:** battery charge/discharge power for the next hour.
- **Reward:** negative electricity cost of the hour (grid import incl. fees, minus feed-in revenue).
- **Methods:** custom Gymnasium env, PPO/DQN (Stable-Baselines3), own tabular Q-learning, rule baselines
  and a PuLP LP optimum with perfect foresight. Everything runs on CPU.

## Status

Work in progress (course project, alfatraining Modul 734).
