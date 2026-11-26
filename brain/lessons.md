# Lessons (append-only)

## 2026-11-24 · Symmetric terminal value is safe
- **Hypothesis:** Symmetric terminal value is safe
- **Experiment:** LP baseline with a symmetric value of the stored energy at midnight.
- **Result:** The LP bought energy at 23:00 and 'sold' it to the terminal value (reward hacking, found by a baseline).
- **Conclusion:** Terminal value must be asymmetric: surplus worth eta*p_min, deficit costs p_mean/eta.
- **Next action:** Implemented terminal_value(); LP and env use the same function.

## 2026-11-24 · kWh-step actions are a good action space
- **Hypothesis:** kWh-step actions are a good action space
- **Experiment:** Discrete kWh-step charge/discharge actions.
- **Result:** Steps too coarse for a 0.3-1 kW household load.
- **Conclusion:** Use mode-based Discrete(5) actions (HOLD/AUTO/SAVE_PV/GRID_HALF/GRID_FULL).
- **Next action:** Env rebuilt with operating modes.

## 2026-11-25 · Q-learning idles the battery at night because of unvisited actions
- **Hypothesis:** Q-learning idles the battery at night because of unvisited actions
- **Experiment:** Counted visits of the not-chosen action in the Q-table.
- **Result:** Unvisited actions were only 1 of 2184 decisions: hypothesis rejected. Real cause: non-Markov reward (start SoC unobserved, terminal value depends on it).
- **Conclusion:** Put delta_soc = SoC now - SoC at 00:00 into the observation.
- **Next action:** Observation extended; delta_soc is always the last entry.

## 2026-11-25 · One seed is enough to compare agents
- **Hypothesis:** One seed is enough to compare agents
- **Experiment:** Q-learning with several seeds.
- **Result:** Seed 42 gave 0.521 EUR/day, seeds ranged 0.44-1.05.
- **Conclusion:** A single seed is misleading.
- **Next action:** Always >= 3 seeds, report mean ± std over seeds.

## 2026-11-25 · A tabular Q-learning agent (480 states) can beat SelfConsumption
- **Hypothesis:** A tabular Q-learning agent (480 states) can beat SelfConsumption
- **Experiment:** Q-learning, 3 seeds, tuned discretisation.
- **Result:** Does not beat SelfConsumption (0.454 EUR/day) on val.
- **Conclusion:** Closed: tabular Q-learning is a teaching baseline, not the Layer-A agent.
- **Next action:** Move to PPO.

## 2026-11-25 · PPO fails to grid-charge for lack of information or exploration
- **Hypothesis:** PPO fails to grid-charge for lack of information or exploration
- **Experiment:** PPO 500k, ent_coef 0 and 0.01 (3 seeds each), obs47 with full-day prices.
- **Result:** PPO ent0 0.450 ± 0.009, ent0.01 0.449 ± 0.011: ties SelfConsumption (0.454), never grid-charges (0.00 kWh/day) while the LP does (0.95). Full-day prices and ent_coef 0.01 did not help.
- **Conclusion:** Looks like an exploration problem: the rare, delayed benefit of grid charging is never found.
- **Next action:** Test a policy that starts from an LP imitation (behaviour cloning).

## 2026-11-25 · Two trainings in parallel are efficient
- **Hypothesis:** Two trainings in parallel are efficient
- **Experiment:** Ran two PPO trainings at once.
- **Result:** Slower than running them one after the other.
- **Conclusion:** Run trainings sequentially.
- **Next action:** Always sequential.

## 2026-11-25 · Streamlit shows new code automatically
- **Hypothesis:** Streamlit shows new code automatically
- **Experiment:** Changed env/config while the viewer ran.
- **Result:** KeyError: price_markup_eur_per_kwh: Streamlit keeps old code in memory.
- **Conclusion:** Restart the viewer after changes to env/, configs/, prices or app/.
- **Next action:** Use fprestart.

## 2026-11-26 · PPO fails to grid-charge because of exploration
- **Hypothesis:** PPO fails to grid-charge because of exploration
- **Experiment:** LP -> mode expert (closest next SoC; gate: >= 0.03 EUR/day better than SC) -> behaviour cloning (30 epochs, holdout acc 0.877) -> BC+PPO 300k steps, lr 1e-4, clip 0.1, ent_coef 0, seeds 0/1/2 (commit 40f10b8).
- **Result:** Mode expert 0.320 EUR/day (gate passed), BC-only 0.405, BC+PPO 0.377 ± 0.012 (67/4/20 better/worse/equal vs SC, val91); grid charging 1.07 (expert) -> 0.44 (BC-only) -> 0.31 kWh/day (BC+PPO).
- **Conclusion:** Partly confirmed: the expert start is needed (PPO 0.450 -> 0.377), but fine-tuning reduces grid charging again (0.44 -> 0.31 kWh/day, noisy long-horizon credit). BC+PPO is the main Layer-A agent. Caveat: checkpoints were selected on 30 of the 91 val days (selection bias).
- **Next action:** Add val_unseen (61 days not used by the callback) to every evaluation; try longer BC training (150 epochs).

## 2026-11-26 · A longer BC pretraining (150 instead of 30 epochs) gives a better imitation and a better BC+PPO agent
- **Hypothesis:** A longer BC pretraining (150 instead of 30 epochs) gives a better imitation and a better BC+PPO agent
- **Experiment:** Only change: BC max_epochs 30->150, patience 5->10 (configs/bc_ppo_e150.yaml); same dataset, PPO fine-tuning (300k steps, lr 1e-4, clip 0.1, 3 seeds) as before.
- **Result:** BC stopped after 148 epochs (best 138): holdout acc 0.877 -> 0.896. BC-only val91 0.405 -> 0.403, val_unseen61 0.438 -> 0.438, grid charge 0.44 -> 0.69 kWh/day. BC+PPO val91 0.377 ± 0.012 -> 0.370 ± 0.012, val_unseen61 0.410 ± 0.013 -> 0.406 ± 0.014, grid charge 0.31 -> 0.55 ± 0.05 kWh/day; but better/worse/equal vs SC on val91 67/4/20 -> 58/14/19 (more days worse than SelfConsumption).
- **Conclusion:** Small, within seed noise on cost (0.004 < std 0.014); the better imitation keeps more grid charging through fine-tuning (0.55 vs 0.31 kWh/day) but pays for it with more bad days. Chosen as current best Layer-A agent by val_unseen (rule), cost gap to LP still 0.106 €/day on val_unseen. BC+PPO captures about 44 % of the SC->LP gap on val_unseen.
- **Next action:** No further BC tuning. Open: BC/KL regulariser against drift of the grid-charging; Layer B (EV).

## 2026-11-26 · Layer B baselines: a price-aware EV rule already captures most of the EV savings, so little headroom is left for RL
- **Hypothesis:** Layer B baselines: a price-aware EV rule already captures most of the EV savings, so little headroom is left for RL
- **Experiment:** Added the EV to the same env (MultiDiscrete([5,3]), 52-dim obs, shortfall penalty 0.79 €/kWh, asymmetric EV terminal value), Layer A bit-identical (golden test). Rules (battery = SelfConsumption): EV_Immediate, EV_PVFirst, EV_SmartCheapest, plus LP (continuous EV power, relaxation = upper bound). Start SoC 0.5 for battery and EV, configs/household_layer_b.yaml, scripts/evaluate_layer_b.py.
- **Result:** val91 / val_unseen61 net cost €/day: Idle battery+EV_Immediate 5.957 / 6.045; EV_Immediate 4.845 / 4.973; EV_PVFirst 3.607 / 3.759; EV_SmartCheapest 2.217 / 2.347; LP 1.787 / 1.875. Opt. gap (vs EV_Immediate) SmartCheapest 0.14, PVFirst 0.60. EV shortfall 0 for all rules and the LP (0 of 78 departures below target). EV charging in NT hours: Immediate 34 %, PVFirst 13 %, SmartCheapest 100 %, LP 91 %. LP also grid-charges the battery (0.99 kWh/day). LP objective equals the env replay (checked, diff < 1e-6). Headroom EV_SmartCheapest - LP: 0.430 €/day = 157 €/year (val91), 0.472 €/day on val_unseen61. Energy balance SmartCheapest: charged 18.9 kWh/day (wallbox) x 0.9 = 17.0 kWh = trip 6.7 + EV SoC change +10.3 kWh/day (every eval day restarts at SoC 0.5 but must leave at 0.8; the surplus is credited at the day's minimum price by the terminal value).
- **Conclusion:** EV_SmartCheapest is the baseline to beat in Layer B and already closes 86 % of the gap between dumb charging and the LP; part of its remaining headroom is probably battery grid-charging (the LP grid-charges 0.99 kWh/day; the Layer A SelfConsumption-to-LP gap was 0.18 €/day, about 40 % of 0.43 - not measured separately in Layer B). An RL agent can win at most about 0.43 €/day (157 €/year) over SmartCheapest, so a plain PPO tying the rule is the likely outcome without an LP-based warm start. Caveat: the terminal value of the EV energy (surplus at p_min) influences absolute costs; comparisons between strategies on the same days are fair.
- **Next action:** No RL yet. If Layer B RL is started: behaviour cloning from the LP (EV continuous power mapped to OFF/PV_ONLY/FAST, battery modes as in Layer A) then PPO fine-tuning, judged against EV_SmartCheapest on val_unseen61 with 3 seeds.
