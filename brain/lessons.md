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

## 2026-11-26 · A fixed EV start SoC of 0.5 inflates the Layer B costs and the headroom
- **Hypothesis:** A fixed EV start SoC of 0.5 inflates the Layer B costs and the headroom
- **Experiment:** EV start SoC at 00:00 = clip(target 0.8 - yesterday's trip / 60 kWh, 0.1, 1) (0.8 after a no-trip day; training adds uniform noise ±0.10), same for the LP; all Layer B baselines re-run on val91 + val_unseen61 (brain layer B, design ev_start_v2, old records superseded and hidden). New LP variant LP_no_batt_grid (battery charges from PV only) to split the headroom.
- **Result:** Net cost val91 / val_unseen61, old (fixed 0.5) -> new: EV_Immediate 4.845 / 4.973 -> 4.402 / 4.662; EV_PVFirst 3.607 / 3.759 -> 3.063 / 3.173; EV_SmartCheapest 2.217 / 2.347 -> 2.311 / 2.459; LP 1.787 / 1.875 -> 1.792 / 1.886; Idle battery + EV_Immediate 5.957 / 6.045 -> 5.514 / 5.733. EV_SmartCheapest wallbox energy 18.9 -> 10.2 kWh/day (trips 6.7), mean EV SoC rise +10.3 -> +2.45 kWh/day. Headroom EV_SmartCheapest - LP: 0.430 / 0.472 -> 0.519 / 0.573 €/day (190 / 209 €/year). Decomposition (new): battery arbitrage LP_no_batt_grid - LP = 0.055 / 0.060 €/day (20 / 22 €/year); EV / coordination EV_SmartCheapest - LP_no_batt_grid = 0.465 / 0.513 €/day (170 / 187 €/year). Sanity check 'EV charged within ±10 % of trip energy' FAILED: stored 9.14 kWh/day vs trips 6.68 (+37 %) for EV_SmartCheapest and 8.99 (+35 %) for the LP; EV_PVFirst +54 %, EV_Immediate +170 % (it charges to 0.8 also on days without a trip). EV shortfall 0 everywhere.
- **Conclusion:** Partly confirmed: the old start inflated the cost of dumb charging (EV_Immediate -0.44 €/day) and the daily SoC rise, but NOT the headroom - it grew (0.43 -> 0.52 €/day), because EV_SmartCheapest got more expensive (+0.09) while the LP stayed put. Only ~10 % of the headroom is battery arbitrage (0.06 €/day); about 90 % (0.47-0.51 €/day) is EV / coordination. This corrects the earlier guess that part of it is battery grid-charging as in Layer A. The ±10 % charge check cannot pass as specified: the 3 modes charge whole hours (about 9.9 kWh stored per FAST hour vs ~7 kWh needed) and the LP is indifferent about surplus bought in the cheapest hour, so both end ~2.4 kWh/day above their start; that surplus earns a terminal credit of 0.47 (rule) / 0.59 (LP) €/day. The headroom is therefore not fully clean: how much of the 0.47 €/day EV part is mode granularity, PV use (LP 1.7 kWh/day from PV, rule 0) or terminal-credit effects is not measured.
- **Next action:** Before any Layer B RL: split the EV/coordination part (e.g. LP with whole-hour EV charging only, LP without EV PV use, or a terminal value that does not credit surplus beyond the start SoC) and decide whether the check should compare stored energy with trips + SoC change. Gate (headroom on val_unseen61 < 0.10 €/day) is NOT triggered: 0.573 €/day.

## 2026-11-26 · EV_SmartCheapest ignored PV and was a straw-man baseline; the strongest realistic rule is EV_SmartPV
- **Hypothesis:** EV_SmartCheapest ignored PV and was a straw-man baseline; the strongest realistic rule is EV_SmartPV
- **Experiment:** Added EV_SmartPV exactly as specified (PV_ONLY if the PV surplus after house and battery >= 1.4 kW, else FAST in the k cheapest remaining home hours, evening planned to 24:00) and the variant EV_SmartPV_dayplan (same, but no evening plan). Replaced the ±10 % charge check by (a) energy balance and (b) SoC rise <= one FAST hour. All Layer B baselines re-evaluated on val91 + val_unseen61 (note v3 strongest rule).
- **Result:** Net cost val91 / val_unseen61: EV_SmartCheapest 2.311 / 2.459; EV_SmartPV (as specified) 2.738 / 2.938 (worse: it recharges to the target every evening, wallbox 20.9 kWh/day, mean EV SoC rise +12.09 kWh/day, terminal credit +3.11 €/day); EV_SmartPV_dayplan 2.134 / 2.275 (EV from PV 1.04 kWh/day, SoC rise +3.39); LP 1.792 / 1.886 (EV from PV 1.53); LP_no_batt_grid 1.846 / 1.946. Energy balance (a) holds for every strategy (|stored - trips - SoC change| < 0.0001 kWh/day). Check (b) holds for PVFirst, SmartCheapest, SmartPV_dayplan and both LPs; EV_Immediate (+11.38) and EV_SmartPV (+12.09) exceed 9.9 kWh and are reported, not enforced. Headroom vs the best rule EV_SmartPV_dayplan: 0.343 / 0.389 €/day (125 / 142 €/year): battery arbitrage 0.055 / 0.060, EV / coordination 0.288 / 0.329 €/day (105 / 120 €/year) - down from 0.519 / 0.573 against EV_SmartCheapest.
- **Conclusion:** EV_SmartPV_dayplan is the Layer B baseline to beat (PV use alone is worth 0.18 €/day over EV_SmartCheapest on val_unseen61); a PV-aware rule closes about a third of the former headroom, so the 'headroom' of 0.57 €/day was partly a weak baseline again. The evening plan of EV_SmartPV is a genuine design flaw (the next morning's start is fixed, so evening charging is bought at evening prices and credited only at the day's minimum), caught by check (b). Gate (headroom on val_unseen61 < 0.10 €/day) not triggered: 0.389 €/day, of which 0.060 battery and 0.329 EV / coordination.
- **Next action:** Part B: Layer B behaviour cloning from the LP + PPO fine-tuning; judge against EV_SmartPV_dayplan on val_unseen61 with 3 seeds.

## 2026-11-26 · The Layer A recipe (LP mode expert -> behaviour cloning -> PPO fine-tuning) also works in Layer B (battery + EV, MultiDiscrete([5,3])), where plain PPO is expected to tie the best rule
- **Hypothesis:** The Layer A recipe (LP mode expert -> behaviour cloning -> PPO fine-tuning) also works in Layer B (battery + EV, MultiDiscrete([5,3])), where plain PPO is expected to tie the best rule
- **Experiment:** Gate: Layer B mode expert (action closest to the LP's next battery and EV SoC in kWh; tie-break EV OFF < PV_ONLY < FAST, then battery order). BC on 1500 train episodes (150 epochs max, patience 10, holdout 10 % of episodes, joint-action accuracy), then PPO 300k steps (lr 1e-4, clip 0.1, ent_coef 0), seeds 0/1/2 sequentially, EvalCallback on the same 30 callback days. Reference: plain PPO 500k, seeds 0/1/2, SB3 defaults. All on val91 + val_unseen61, baseline = EV_SmartPV_dayplan.
- **Result:** val91 / val_unseen61 €/day: best rule EV_SmartPV_dayplan 2.134 / 2.275; LP 1.792 / 1.886; mode expert 1.971 / 2.070 (gate: +0.205 vs best rule on val_unseen61, needed 0.10); BC-only 2.240 / 2.305 (joint holdout accuracy 0.841, 121 epochs); BC+PPO 2.010 ± 0.035 / 2.134 ± 0.052 (3 seeds); plain PPO 2.110 ± 0.030 / 2.259 ± 0.045. On val_unseen61 BC+PPO beats the best rule by 0.141 €/day (about 51 €/year): gap to the LP 0.64 (closes 36 % of the rule-to-LP gap), better/worse/equal vs the rule 43.7/14.3/3.0 days; plain PPO ties it (gap 0.96, 19.7/40.3/1.0). Battery grid charging: LP 1.09, expert 1.26, BC-only 1.00, BC+PPO 0.30 ± 0.13, PPO 0.00 kWh/day. EV from PV (kWh/day): rule 1.08, BC+PPO 1.55, LP 1.59. Cost of the agent: EV shortfall 0.09 kWh/day (4 / 5 / 5 of 54 departures below target per seed; rules and LP 0), plain PPO 0.02.
- **Conclusion:** Confirmed: the warm start from the LP is what lets PPO beat a strong rule; plain PPO only ties it, as in Layer A. BC+PPO is the current best Layer B agent (by val_unseen61). Same pattern as Layer A: fine-tuning loses much of the LP's battery grid charging (1.26 -> 0.30 kWh/day), and unlike the rules the agent occasionally misses the EV target (about 9 % of departures, priced at 0.79 €/kWh inside the cost). Caveats: checkpoints chosen on 30 of the 91 val days (hence val_unseen61), terminal credit of EV surplus unchanged, no hyper-parameter tuning, test split untouched.
- **Next action:** Open: a BC/KL regulariser or a reward term against drift (grid charging, EV shortfall); test split once at the very end with --final.

## 2026-11-26 · Safe RL: an EV safety shield removes all departure misses of the Layer B agents at a small cost
- **Hypothesis:** Safe RL: an EV safety shield removes all departure misses of the Layer B agents at a small cost
- **Experiment:** EVSafetyShield wraps any policy at evaluation time (no retraining): when the EV is home with a departure ahead and need > (home hours left - 1) x e_fast - 0.5 kWh, the EV action is forced to FAST; battery action unchanged; overrides are logged in info. PPO (3 seeds), mode expert, BC-only and BC+PPO (3 seeds) with and without the shield on val91 + val_unseen61 (recorded as '<name>+Shield').
- **Result:** Departures below target (val_unseen61, 54 departures): PPO 1/0/0 -> 0/0/0, mode expert 7 -> 0, BC-only 10 -> 0, BC+PPO 4/5/5 -> 0/0/0 (EV shortfall 0.09 -> 0.00 kWh/day). Net cost val91 / val_unseen61 €/day, plain -> shielded: PPO 2.110 / 2.259 -> 2.103 / 2.249; mode expert 1.971 / 2.070 -> 2.026 / 2.109; BC-only 2.240 / 2.305 -> 2.173 / 2.243; BC+PPO 2.010 ± 0.035 / 2.134 ± 0.052 -> 2.051 ± 0.038 / 2.144 ± 0.039. Cost of safety (shielded - plain, val91 / val_unseen61): BC+PPO +0.041 / +0.010 €/day, mode expert +0.056 / +0.039, BC-only -0.067 / -0.063, PPO -0.007 / -0.010. Shield overrides: BC+PPO 0.08 hours/day, BC-only 0.16, mode expert 0.11, PPO 0.01. Best rule EV_SmartPV_dayplan 2.134 / 2.275, LP 1.792 / 1.886.
- **Conclusion:** The shield removes every departure miss for 0.01 €/day (val_unseen61) to 0.04 €/day (val91) on BC+PPO; for the weaker policies it even saves money because a missed kWh costs 0.79 €/kWh. BC+PPO+Shield (2.144 ± 0.039 on val_unseen61) is still 0.131 €/day (about 48 €/year) better than the best rule and closes 34 % of the rule-to-LP gap (gap 0.66), with zero missed departures -> current best Layer B agent (safety first: a policy that misses departures is not deployable). The shield only protects the EV target; battery behaviour (grid charging 0.30 vs LP 1.09 kWh/day) is untouched. Caveat: the shield uses the known departure hour and the cost of a miss in the reward is the same 0.79 €/kWh; the margin 0.5 kWh was not tuned.
- **Next action:** Layer B is finished for now (agent + shield). Open: BC/KL regulariser against the loss of grid charging; test split once at the very end with --final.

## 2026-11-27 · Plain DQN ties the best rule like plain PPO, because epsilon-greedy rarely finds profitable grid-charging sequences
- **Hypothesis:** Plain DQN ties the best rule like plain PPO, because epsilon-greedy rarely finds profitable grid-charging sequences
- **Experiment:** SB3 DQN (MlpPolicy 256x256, lr 1e-4, buffer 200k, learning_starts 10k, batch 256, train_freq 4, target update 2000, eps 1.0 -> 0.05 over 30 %, 500k steps, 4 envs, no tuning), seeds 0/1/2, Layer A (Discrete(5)) and Layer B (FlattenEVAction, Discrete(15)); best EvalCallback checkpoint; val91 + val_unseen61; Layer B with and without EVSafetyShield. About 3 min per run (about 2.8k steps/s). Layer B seed 0 was interrupted once at 240k steps (process killed, no traceback) and retrained from scratch.
- **Result:** Layer A: EvalCallback (30 callback days) 0.343 / 0.361 / 0.370 €/day, but val_unseen61 0.463 ± 0.007 (val91 0.428 ± 0.003) -> about 0.1 €/day selection bias. Against val_unseen61: SelfConsumption 0.492, plain PPO 0.489 ± 0.008, DQN 0.463 ± 0.007 (gap 0.85), BC+PPO 0.406 ± 0.014, LP 0.299; grid charging DQN 0.14 kWh/day (PPO 0.00, BC+PPO 0.67). Layer B val_unseen61: DQN 2.982 ± 0.113 €/day with 5/7/5 of 54 departures missed (EV shortfall 0.68 kWh/day); with shield 2.495 ± 0.098, 0 missed (cost of safety -0.487, negative because a miss costs 0.79 €/kWh); best rule 2.275, plain PPO 2.259, BC+PPO+Shield 2.144, LP 1.886; DQN grid charging 0.14 kWh/day.
- **Conclusion:** Partly confirmed. DQN beats plain PPO slightly in Layer A (0.463 vs 0.489, difference 0.026 €/day, about 3 seed std; the replay buffer probably reuses rare grid-charging transitions, not tested) but does not beat BC+PPO; the 30-day callback curve (0.343) was misleading because of selection bias. In Layer B plain DQN is clearly worse than the best rule (2.495 shielded vs 2.275) and worse than plain PPO (2.249 shielded): 15 actions plus the EV departure constraint are hard for epsilon-greedy. The comparison is one fixed config, no tuning, so it ranks algorithms only under this config. All numbers use the OLD §14a tariff (v1) and are recomputed after the tariff fix.
- **Next action:** Fix the §14a tariff (official Netze BW 2026) and rerun everything on v2.

## 2026-11-27 · A Layer B mode expert that is shielded during the rollout passes the gate (>= 0.10 €/day better than the best rule on val_unseen61) that the unshielded expert failed on tariff v2
- **Hypothesis:** A Layer B mode expert that is shielded during the rollout passes the gate (>= 0.10 €/day better than the best rule on val_unseen61) that the unshielded expert failed on tariff v2
- **Experiment:** Tariff v2 (Netze BW 2026: NT 10-14, HT 17-22, all quarters). Gate on the unshielded expert FAILED (+0.073 vs EV_SmartPV_dayplan). Decision (user, 2026-11-27): the gate compares deployable vs deployable, i.e. the expert behind the EVSafetyShield, threshold unchanged at 0.10 (not tuned after seeing results); the Layer B BC dataset stores the actions executed after the shield. Both experts are recorded in the brain.
- **Result:** val_unseen61 €/day: best rule EV_SmartPV_dayplan 2.651; unshielded expert 2.577 (9 of 54 departures missed, +0.073 -> FAIL); shielded expert 2.483 (0 of 54 missed, +0.167 -> PASS). val91: 2.459 unshielded, 2.374 shielded. LP 2.268.
- **Conclusion:** The v2 gate failed because the mode expert's whole-hour EV rounding misses 9/54 departures (night charging is tighter under HT 17-22); a missed kWh costs 0.79 €/kWh, so the shield even makes the expert cheaper (-0.094 €/day). Fix: shield inside the expert rollout, so BC does not clone missed departures. Threshold unchanged. Caveat: this changes what the gate means compared with v1 (unshielded expert, +0.205), so v1 and v2 gate numbers are not directly comparable.
- **Next action:** Layer B BC -> BC+PPO (3 seeds), evaluated with and without shield; then plain PPO and DQN on v2.

## 2026-11-27 · Grid-fee windows came from a secondary source; the official Netze BW Preisblatt 2026 has NT 10-14, HT 17-22, all quarters → all results recomputed.
- **Hypothesis:** Grid-fee windows came from a secondary source; the official Netze BW Preisblatt 2026 has NT 10-14, HT 17-22, all quarters → all results recomputed.
- **Experiment:** Tariff netzebw_2026_v2 (NT 3.03 / ST 7.57 / HT 11.06 ct, all quarters); re-ran rules, LP, mode expert, BC+PPO A+B, plain PPO A+B, DQN A+B on val_unseen61 (3 seeds).
- **Result:** Layer A: LP 0.299→0.302, SelfConsumption 0.492→0.458, BC+PPO 0.406→0.375, DQN 0.463→0.423, PPO 0.489→0.444; RL grid charging 0.85 kWh/day, 83 % in NT 10-14 (LP only 56 %). Layer B: LP 1.886→2.268, best rule 2.275→2.651, headroom 0.389→0.383; BC+PPO+Shield 2.529 ± 0.016 (0/54 missed), unshielded 2.825 ± 0.043 (9.7/54 missed), PPO+Shield 2.655, DQN+Shield 2.796. Cost of safety negative for all agents (shortfall 0.79 €/kWh).
- **Conclusion:** Ranking unchanged: BC+PPO best in both layers, DQN between BC+PPO and plain PPO in A, worse than rules in B. Layer B BC+PPO+Shield now beats the best rule by 0.122 €/day (was 0.131 on v1). Higher HT 17-22 cost makes night charging tighter, so unshielded B agents miss more departures.
- **Next action:** Final test split evaluation only at the very end with --final; viewer restart (fprestart).

## 2026-11-27 · Layer B v2: BC trained on shielded expert data still misses 9.7/54 departures without the shield → safety is not learned reliably by imitation; it must be enforced at runtime (shield).
- **Hypothesis:** Layer B v2: BC trained on shielded expert data still misses 9.7/54 departures without the shield → safety is not learned reliably by imitation; it must be enforced at runtime (shield).
- **Experiment:** BC+PPO (Layer B) on a dataset rolled out with the shielded mode expert (0/54 missed), evaluated on val_unseen61 with and without EVSafetyShield, tariff v2, 3 seeds.
- **Result:** Without shield 2.825 ± 0.043 €/day, 9.7 of 54 departures missed, shortfall 0.44 kWh/day; with shield 2.529 ± 0.016, 0 of 54 missed. Plain PPO misses 6.7, DQN 9.3, BC-only 10.0 of 54 without shield.
- **Conclusion:** Imitating a safe expert does not make the learned policy safe; the shield is a required runtime component, and cost of safety is negative (−0.297 €/day) because a missed departure costs 0.79 €/kWh. Also fixed two reporting inconsistencies: Layer B optimality gap now uses EV_SmartPV_dayplan = 1.00 (was EV_Immediate), and grid-charge kWh/day is one shared function (the histogram script had averaged over 91 val days, the tables over val_unseen61: BC+PPO A 0.72 vs 0.85, B 0.70 vs 0.88; same formula).
- **Next action:** Slides: use the corrected tables; no new training.

## 2026-11-30 · Learning curves (callback days, v2, 3 seeds) show how PPO, DQN and BC+PPO approach the rules
- **Hypothesis:** Learning curves (callback days, v2, 3 seeds) show how PPO, DQN and BC+PPO approach the rules
- **Experiment:** Plotted evaluations.npz of the v2 runs (30 callback days), BC-only as step 0, Layer B unshielded plus final model with shield; evaluation only
- **Result:** Layer A: PPO 0.95 -> 0.36 and DQN 0.36-0.48 -> 0.39, both end near but not below SelfConsumption 0.353; BC+PPO starts at 0.294 (after BC) and ends 0.299, always below the rule. Layer B (no shield): PPO 7.7 -> 2.30, DQN 7.3 -> 2.75, BC+PPO 2.29 -> 2.34, none below EV_SmartPV_dayplan 2.193; with shield final PPO 2.299, DQN 2.400, BC+PPO 2.211 (misses 4.7/7.3/5.0 of 24 -> 0)
- **Conclusion:** Plain RL needs ~150-250k steps just to reach rule level, BC gives that level at step 0 and fine-tuning only adds noise (+/-0.01 A, +/-0.1 B); the shield is what brings Layer B near the rule. Callback-day numbers are optimistic, official ones are val_unseen61.
- **Next action:** None (figures and results/learning_curves.md for the slides)

## 2026-11-30 · PPO fine-tuning adds value over BC-only, and the win over the best rule is significant (val_unseen61, per-day paired bootstrap)
- **Hypothesis:** PPO fine-tuning adds value over BC-only, and the win over the best rule is significant (val_unseen61, per-day paired bootstrap)
- **Experiment:** Recorded BC_only_e150 and BC_only_layer_b_shield (saved bc_only models, 1 model per layer), paired per-day differences with 95% bootstrap CI (10k resamples, seed 0)
- **Result:** Layer A: BC-only 0.392 vs BC+PPO 0.375 (diff -0.018, CI [-0.043, +0.000], not significant); BC+PPO vs SelfConsumption -0.083 [-0.114, -0.055], BC-only -0.066 [-0.100, -0.034]. Layer B +Shield: BC-only 2.638 vs BC+PPO 2.529 (diff -0.109 [-0.163, -0.061], significant); BC+PPO vs EV_SmartPV_dayplan -0.122 [-0.201, -0.048], BC-only -0.013 [-0.104, +0.075] (not significant). All val_unseen61 numbers come from best_model.zip.
- **Conclusion:** BC alone already beats the rule in A; fine-tuning adds a small, not significant gain in A but a significant one in B, where BC-only is only on par with the rule. Days are autocorrelated, CIs are optimistic. Note: the first script run recorded the BC_only strategies twice (identical duplicates in runs.jsonl, append-only).
- **Next action:** None

## 2026-12-01 · The trained agents (trained at 10 % forecast noise) stay better than the strongest rule when the PV/load forecast noise is 0 % or 25 %
- **Hypothesis:** The trained agents (trained at 10 % forecast noise) stay better than the strongest rule when the PV/load forecast noise is 0 % or 25 %
- **Experiment:** Evaluation only on val_unseen61, tariff v2: noise 0/10/25 % on future PV and load, 5 noise seeds per level > 0 (mean per day), 3 model seeds per agent, Layer B behind EVSafetyShield; rules use no forecast, LP perfect foresight; paired bootstrap (10k, seed 0). Records carry noise_level and are excluded from the leaderboard.
- **Result:** Layer A BC+PPO 0.379 / 0.377 / 0.378 (0/10/25 %), PPO 0.444 flat, DQN 0.423 / 0.424 / 0.425, SelfConsumption 0.458, LP 0.302; BC+PPO vs SC -0.081 [-0.112, -0.053] at 10 %. Layer B +Shield BC+PPO 2.528 / 2.534 / 2.540 (25 % vs 0 %: +0.012 [+0.005, +0.020]), PPO 2.656 / 2.655 / 2.657, DQN 2.795 / 2.793 / 2.796, rule 2.651, LP 2.268; BC+PPO vs rule -0.111 [-0.187, -0.039] at 25 %; 0 of 54 EV misses at all levels. Official 0.375 / 2.529 were measured at 10 % noise with reset seed 0 (noise 0 gives 0.379 / 2.528).
- **Conclusion:** Robust: all effects are at most 0.012 €/day, the ranking and the win over the strongest rule do not change. Only Layer B BC+PPO shows a small significant degradation. Plain PPO and DQN look insensitive, probably because they barely use the PV/load forecast. Unbiased noise only, up to 2.5x the training level; systematic forecast bias not tested.
- **Next action:** None (figures forecast_noise_layer_a/b for the slides)

## 2026-12-01 · A model-based MPC (rolling-horizon LP with noisy PV/load forecasts, exact prices) is a stronger baseline than the best rule and is beaten by BC+PPO
- **Hypothesis:** A model-based MPC (rolling-horizon LP with noisy PV/load forecasts, exact prices) is a stronger baseline than the best rule and is beaten by BC+PPO
- **Experiment:** MPC_LP: re-solve solve_day every hour from the real SoC (B: EV SoC/availability) to 24:00, same terminal value (vs 00:00 energy, whole-day p_min/p_mean), PV/load +1..+6 h from the agents' observation and later hours with the same noise model and reset seed; first hour mapped to the closest discrete action (expert_mode / expert_action_b); Layer B behind EVSafetyShield. val_unseen61, tariff v2, noise 0/10/25 % (5 noise seeds), paired bootstrap vs BC+PPO and best rule. Evaluation only; records carry noise_level (off the leaderboard).
- **Result:** Layer A: MPC_LP 0.315 / 0.321 / 0.342 €/day vs BC+PPO 0.379 / 0.377 / 0.378, SelfConsumption 0.458, LP 0.302; MPC - BC+PPO -0.063 [-0.093, -0.039], -0.056 [-0.083, -0.033], -0.036 [-0.062, -0.012]. Layer B (+Shield): MPC_LP 2.448 / 2.446 / 2.461 vs BC+PPO 2.528 / 2.534 / 2.540, rule 2.651, LP 2.268; MPC - BC+PPO -0.080 [-0.116, -0.045], -0.087 [-0.124, -0.053], -0.079 [-0.117, -0.043]; 0/54 misses, 9 shield hours. Runtime 0.17 (A) / 0.21 (B) s/day vs BC+PPO ~0.01. On the 14-day sample a 1-hour-horizon MPC (1.540) is worse than SelfConsumption (1.427).
- **Conclusion:** Second half rejected: MPC_LP beats BC+PPO significantly in both layers at every noise level and closes 74-91 % (A) / 50-53 % (B) of the rule-to-LP gap vs 51 % / 29-32 % for BC+PPO. It degrades with noise (A margin 0.063 -> 0.036 at 25 %), BC+PPO does not. MPC has the exact model; noise is unbiased and independent; CIs optimistic (autocorrelated days).
- **Next action:** Slides: present MPC_LP as the model-based reference; BC+PPO's advantage is speed and no runtime model. Optional: biased or correlated forecast errors.

## 2026-12-19 · Rewriting the author of the one unpushed commit (private Gmail -> GitHub no-reply) changes nothing but that commit's hash
- **Hypothesis:** Rewriting the author of the one unpushed commit (private Gmail -> GitHub no-reply) changes nothing but that commit's hash
- **Experiment:** 2026-12-19: GitHub GH007 refused the push of 2b0a8a2 (author/committer Gmail). Backup: /tmp/flexpilot_before_author_fix.bundle + tag backup-before-author-fix. git commit --amend with author and committer set to the no-reply address, original author and committer dates kept (git filter-repo not installed). Repo-local user.email set to the no-reply address.
- **Result:** Only 2b0a8a2 -> f32b0c7 changed (old->new hashes in brain/commit_map.tsv); same tree 657a4c9, same message and dates. No runs.jsonl record has git_commit 2b0a8a2; all 16 distinct git_commit values in runs.jsonl are older commits, unchanged and still reachable from HEAD.
- **Conclusion:** runs.jsonl stays valid without edits. If a git_commit value in runs.jsonl (or elsewhere) cannot be found with git show, look it up in the old column of brain/commit_map.tsv and use the new hash.
- **Next action:** Commit new work only with the no-reply address (repo-local user.email); push decision is the user's

## 2026-12-19 · BC+PPO keeps its significant win over the pre-fixed strongest rule on the unseen test year 2026 (322 days), and MPC_LP stays the stronger model-based baseline
- **Hypothesis:** BC+PPO keeps its significant win over the pre-fixed strongest rule on the unseen test year 2026 (322 days), and MPC_LP stays the stronger model-based baseline
- **Experiment:** Single final test (scripts/final_test.py --final, commit 1d505e6): split test 2026-01-01..2026-11-20 (322 days), tariff v2, forecast_noise 0.10, reset seed 0, start SoC 0.5; rules, BC+PPO/PPO/DQN (3 seeds each, same best_model.zip as val_unseen), MPC_LP (seed 0 only), LP; Layer B agents and MPC behind the shield. Reference fixed in advance: SelfConsumption (A), EV_SmartPV_dayplan (B). 19 records split=test final=true.
- **Result:** A €/day: LP -1.013, MPC_LP -0.978 (gap 0.20), BC+PPO -0.967 ± 0.002 (0.26), DQN -0.921, PPO -0.920, SelfConsumption -0.833, PriceThreshold -0.598, Idle 0.447. BC+PPO - SC -0.133 [-0.155, -0.112] (160/8/154); MPC - BC+PPO -0.011 [-0.025, +0.002] n.s. B €/day: LP 0.993, MPC_LP+Shield 1.440 (0.56), BC+PPO+Shield 1.544 ± 0.022 (0.69), PPO+Shield 1.670, rule 1.788, DQN+Shield 1.852; BC+PPO - rule -0.244 [-0.343, -0.152]; MPC - BC+PPO -0.104 [-0.133, -0.075]. EV misses: shielded agents and MPC 0/282, rules EV_SmartPV_dayplan and EV_SmartPV 9/282.
- **Conclusion:** Confirmed: BC+PPO beats the strongest rule in both layers on the test year, with larger absolute savings than on val_unseen61 (2026: daily price spread 15.8 vs 8.1 ct, negative-price hours 1.46 vs 0.34/day, summer PV). Layer B gap unchanged (0.69 vs 0.68). MPC_LP stays best in Layer B but its Layer A lead is no longer significant (one noise draw only). The unshielded best rule misses EV targets on the test year. Per-month causes (Dunkelflaute) not analysable: per-day results not stored, no re-run.
- **Next action:** Test split is used up; no further model selection on it. README/slides: report these numbers as final.
