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
