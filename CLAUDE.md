# FlexPilot: project rules

RL course project for alfatraining module "Reinforcement Learning" (Modul 734); presentation 18.12.2026.
An RL agent decides every hour how a German household charges/discharges its home battery to minimise
electricity cost under dynamic day-ahead prices and §14a EnWG time-variable grid fees.
Explain in English; give important terms also in German.

## Layer plan
- **A:** home battery (current focus)
- **B:** + EV charging
- **C:** + heat pump
Methods: custom Gymnasium env, PPO/DQN (Stable-Baselines3), own tabular Q-learning, rule baselines,
PuLP LP optimum with perfect foresight. Config in `configs/household_default.yaml`.

## Hard constraints
- CPU only. CPU torch is allowed (index https://download.pytorch.org/whl/cpu); NEVER install CUDA packages.
- Run everything in WSL (Ubuntu), project in ~/flexpilot, `uv` + Python 3.12.
- Ask before adding any new dependency.
- Ask before any download larger than 1 GB.
- Never print or commit credentials. `.env` and `data/raw` are git-ignored and never committed.
- Work in phases; after each phase stop, summarise, wait for the user's OK.

## Code
- English code comments and docstrings; type hints everywhere.
- pytest tests for every module. Lint: `uv run ruff check`; tests: `uv run pytest`.

## Git
- Commits show only the user's name. NEVER add a "Co-Authored-By: Claude" line or any other
  Claude/AI attribution to commit messages or PR descriptions.
- Commit/push only when asked.

## Developer shortcuts (how to open the project)
Defined in `scripts/dev_shortcuts.sh`, sourced from `~/.bashrc` (Ubuntu terminal).

| Command | What it does |
|---|---|
| `flexpilot` | `cd ~/flexpilot` and activate `.venv` (alias in `~/.bashrc`) |
| `fpdash` | start the Streamlit live viewer (http://localhost:8502) and TensorBoard (http://localhost:6006, logdir `results/runs`) in the background, each only if its port is free, and open both in the Windows browser |
| `fpstop` | stop the viewer and TensorBoard |
| `fprestart` | `fpstop`, wait 2 s, `fpdash` (reloads changed code) |
| `fpcode` | open the project in VS Code |
| `fpclaude` | start Claude Code in `~/flexpilot` |

Typical session start: Ubuntu app (not PowerShell) → `fpdash` → `fpcode` → `fpclaude`.
Logs: `/tmp/fp_streamlit.log`, `/tmp/fp_tensorboard.log`.

RULES for Claude Code:
- a) When the user asks how to open/start/stop the project, answer with these commands.
- b) After any change to `src/flexpilot/env/`, `configs/`, prices or `app/`, remind the user at the end to run
  `fprestart`: Streamlit keeps old code in memory (example: `KeyError: price_markup_eur_per_kwh` on 25.11.2026).
- c) Always run inside the Ubuntu terminal in WSL, never via `wsl.exe` from Windows; scratch files go to `/tmp`,
  not to Windows paths.
- d) Never edit Claude Docs / project documents outside the repo without asking the user first.
- e) Never use `pgrep -f` with a pattern that appears in your own command line; use the `[x]yz` trick or a saved PID.

## Project brain
Persistent memory in `brain/` (committed): `runs.jsonl` (every evaluated run), `BRAIN.md` (leaderboard,
current best, open/rejected hypotheses, working rules), `lessons.md` (dated lessons). CLI: `scripts/brain.py`.
- At the start of every task read `brain/BRAIN.md` and the last 10 entries of `brain/lessons.md`.
- Never repeat a rejected experiment without saying so.
- After every experiment add one `lessons.md` entry with real numbers (`uv run python scripts/brain.py add-lesson ...`).
- Never edit or delete existing lines in `runs.jsonl` (append-only). Evaluations go through
  `flexpilot.eval.evaluate.evaluate_strategy`, which records them and refreshes the leaderboard.
- New trainings warm-start from the best config/model in the brain when that makes sense.
- Choose models by `val_unseen` (61 days not used by the EvalCallback), not by val91.
- The test split needs an explicit `--final` flag and is evaluated once, at the very end.
