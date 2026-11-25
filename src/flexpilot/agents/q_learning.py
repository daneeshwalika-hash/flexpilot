"""Tabular Q-learning (own implementation, NumPy only) for FlexHomeEnv-v0.

State (Zustand): a coarse discretisation of RAW env values, read through the env's public
helpers ``current_inputs()`` (PV, load, SoC, buy price of the hour about to be played) and
``day_inputs()`` (the day-ahead buy prices of the whole day, known since ~13:00 the day before).
The noisy, normalised observation vector is NOT used.

    soc_bin      0..9  10 equal bins between soc_min and soc_max
    price_level  0..2  0 low (<= day's 25 % quantile), 2 high (>= 75 % quantile), else 1 mid
    hour_block   0..5  hour // 4 (00-03, 04-07, ..., 20-23)
    pv_surplus   0..1  1 if pv > load else 0
    rel_soc      0..2  ONLY in hour block 5 (20-24 h): SoC relative to the episode start,
                       0 below start - 5 pp, 1 around start, 2 above start + 5 pp

The terminal value prices the stored-energy change since 00:00, so in the last block the agent
must know whether it is above or below its start SoC (otherwise e.g. "keep the battery full"
and "keep it as it was" look like the same state). Index formula (480 states):

    base     = ((soc_bin * 3 + price_level) * 6 + hour_block) * 2 + pv_surplus      0..359
    state_id = base                                   blocks 0-4, and block 5 with rel_soc 1
    state_id = 360 + 60 * (rel_soc // 2)              block 5 with rel_soc 0 -> 360..419,
               + (soc_bin * 3 + price_level) * 2 + pv_surplus       rel_soc 2 -> 420..479

i.e. the original 360 states are unchanged ("around start" in block 5 reuses them) and block 5
gets 2 x 60 extra states.

Actions: the env's 5 operating modes (HOLD, AUTO, SAVE_PV, GRID_HALF, GRID_FULL). Greedy
actions consider only (state, action) pairs visited during training; a state never visited
falls back to AUTO (self-consumption).

Update rule (Q-Lernregel, off-policy TD control):

    Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') * (1 - terminated) - Q(s,a))
"""

from __future__ import annotations

import datetime as dt
import math
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import N_MODES, STEPS_PER_EPISODE, Mode

N_SOC_BINS = 10
N_PRICE_LEVELS = 3
N_HOUR_BLOCKS = 6
N_PV_STATES = 2
N_BASE_STATES = N_SOC_BINS * N_PRICE_LEVELS * N_HOUR_BLOCKS * N_PV_STATES  # = 360
LAST_BLOCK = N_HOUR_BLOCKS - 1  # 20-24 h, where rel_soc is used
N_REL_SOC = 3
REL_AROUND = 1
N_LAST_BLOCK_SUB = N_SOC_BINS * N_PRICE_LEVELS * N_PV_STATES  # = 60 states per rel_soc level
N_STATES = N_BASE_STATES + (N_REL_SOC - 1) * N_LAST_BLOCK_SUB  # = 480
REL_SOC_BAND = 0.05  # +-5 percentage points around the start SoC
HOURS_PER_BLOCK = 24 // N_HOUR_BLOCKS
PRICE_QUANTILES = (0.25, 0.75)
FALLBACK_ACTION = int(Mode.AUTO)  # greedy action in a state never visited


# ---------------------------------------------------------------------------------------
# Discretiser
# ---------------------------------------------------------------------------------------
def soc_bin(soc: float, soc_min: float, soc_max: float) -> int:
    """SoC bin 0..9: 10 equal-width bins on [soc_min, soc_max] (soc_max falls into bin 9)."""
    frac = (soc - soc_min) / (soc_max - soc_min)
    return int(min(max(math.floor(frac * N_SOC_BINS), 0), N_SOC_BINS - 1))


def price_level(price: float, q_low: float, q_high: float) -> int:
    """0 low (price <= q_low), 2 high (price >= q_high), otherwise 1 mid."""
    if price <= q_low:
        return 0
    if price >= q_high:
        return 2
    return 1


def hour_block(hour: int) -> int:
    """4-hour block 0..5."""
    return int(hour) // HOURS_PER_BLOCK


def rel_soc_level(delta_soc: float, band: float = REL_SOC_BAND) -> int:
    """0 below start - band, 2 above start + band, otherwise 1 (around the start SoC)."""
    if delta_soc < -band:
        return 0
    if delta_soc > band:
        return 2
    return REL_AROUND


def state_id(soc_b: int, price_l: int, hour_b: int, pv_surplus: int, rel_soc: int = REL_AROUND) -> int:
    """Flat state index 0..479 (formula in the module docstring); rel_soc only matters in block 5."""
    if not (0 <= soc_b < N_SOC_BINS and 0 <= price_l < N_PRICE_LEVELS and 0 <= hour_b < N_HOUR_BLOCKS
            and 0 <= pv_surplus < N_PV_STATES and 0 <= rel_soc < N_REL_SOC):  # fmt: skip
        raise ValueError(f"state part out of range: {(soc_b, price_l, hour_b, pv_surplus, rel_soc)}")
    if hour_b != LAST_BLOCK or rel_soc == REL_AROUND:
        return ((soc_b * N_PRICE_LEVELS + price_l) * N_HOUR_BLOCKS + hour_b) * N_PV_STATES + pv_surplus
    offset = N_BASE_STATES + N_LAST_BLOCK_SUB * (rel_soc // 2)
    return offset + (soc_b * N_PRICE_LEVELS + price_l) * N_PV_STATES + pv_surplus


def decode_state(sid: int) -> tuple[int, int, int, int, int]:
    """Inverse of ``state_id``: (soc_bin, price_level, hour_block, pv_surplus, rel_soc).

    rel_soc is 1 (around start) for every base state, including blocks 0-4 where it is unused.
    """
    sid = int(sid)
    if not 0 <= sid < N_STATES:
        raise ValueError(f"state id {sid} out of range 0..{N_STATES - 1}")
    if sid >= N_BASE_STATES:
        rel_idx, sub = divmod(sid - N_BASE_STATES, N_LAST_BLOCK_SUB)
        rest, pv = divmod(sub, N_PV_STATES)
        sb, pl = divmod(rest, N_PRICE_LEVELS)
        return sb, pl, LAST_BLOCK, pv, 2 * rel_idx
    sid, pv = divmod(sid, N_PV_STATES)
    sid, hb = divmod(sid, N_HOUR_BLOCKS)
    sb, pl = divmod(sid, N_PRICE_LEVELS)
    return sb, pl, hb, pv, REL_AROUND


class Discretiser:
    """Maps the env's current raw state to a state id (day price quantiles cached per day)."""

    def __init__(self) -> None:
        self._cache: dict[tuple[int, dt.date], tuple[float, float]] = {}

    def day_quantiles(self, env: FlexHomeEnv) -> tuple[float, float]:
        """(25 %, 75 %) quantiles of the episode day's buy prices."""
        key = (id(env), env.date)
        if key not in self._cache:
            buy = env.day_inputs()["buy_price"].to_numpy()
            lo, hi = np.quantile(buy, PRICE_QUANTILES)
            self._cache[key] = (float(lo), float(hi))
        return self._cache[key]

    def encode(self, env: FlexHomeEnv) -> int:
        """State id of the hour about to be played (after the last step: hour 23 again; unused)."""
        now = env.current_inputs()
        lo, hi = self.day_quantiles(env)
        return state_id(
            soc_bin(now["soc"], env.battery.soc_min, env.battery.soc_max),
            price_level(now["buy_price"], lo, hi),
            hour_block(int(now["hour"])),
            int(now["pv_kw"] > now["load_kw"]),
            rel_soc_level(env.delta_soc),
        )


# ---------------------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------------------
def epsilon_decay_rate(eps_start: float, eps_end: float, n_episodes: int, decay_fraction: float = 0.8) -> float:
    """Per-episode factor so that eps_start * rate**k reaches eps_end at k = decay_fraction * n_episodes."""
    k = max(decay_fraction * n_episodes, 1.0)
    return float((eps_end / eps_start) ** (1.0 / k))


class QLearningAgent:
    """Tabular epsilon-greedy Q-learning with a seeded own RNG.

    Epsilon decays exponentially per episode from ``epsilon_start`` to ``epsilon_end``, which is
    reached at ``decay_fraction`` of ``n_episodes`` and held afterwards. Call ``start_episode(k)``
    at the start of episode k (0-based) to set epsilon.
    """

    def __init__(
        self,
        n_states: int = N_STATES,
        n_actions: int = N_MODES,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        n_episodes: int = 20_000,
        decay_fraction: float = 0.8,
        seed: int = 42,
    ) -> None:
        self.n_states, self.n_actions = n_states, n_actions
        self.alpha, self.gamma = alpha, gamma
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.n_episodes, self.decay_fraction = n_episodes, decay_fraction
        self.seed = seed
        self.decay_rate = epsilon_decay_rate(epsilon_start, epsilon_end, n_episodes, decay_fraction)
        self.epsilon = epsilon_start
        self.q = np.zeros((n_states, n_actions), dtype=np.float64)
        self.visits = np.zeros((n_states, n_actions), dtype=np.int64)
        self.rng = np.random.default_rng(seed)

    def hyperparameters(self) -> dict[str, float | int]:
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay_rate": self.decay_rate,
            "decay_fraction": self.decay_fraction,
            "n_episodes": self.n_episodes,
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "seed": self.seed,
        }

    def epsilon_at(self, episode: int) -> float:
        return max(self.epsilon_end, self.epsilon_start * self.decay_rate**episode)

    def start_episode(self, episode: int) -> None:
        self.epsilon = self.epsilon_at(episode)

    def greedy(self, s: int) -> int:
        """Best action among those visited in state s (Q = 0 of a never-tried action is not an estimate).

        If no action was visited in s, fall back to AUTO. np.argmax breaks ties by the lowest
        action index (deterministic).
        """
        visited = self.visits[s] > 0
        if not visited.any():
            return FALLBACK_ACTION
        return int(np.argmax(np.where(visited, self.q[s], -np.inf)))

    def act(self, s: int, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy(s)

    def update(self, s: int, a: int, r: float, s_next: int, terminated: bool) -> float:
        """One Q-learning step; returns the TD error."""
        target = r + self.gamma * float(self.q[s_next].max()) * (1.0 - float(terminated))
        td = target - self.q[s, a]
        self.q[s, a] += self.alpha * td
        self.visits[s, a] += 1
        return float(td)

    # Persistence --------------------------------------------------------------------
    @staticmethod
    def visits_path(path: str | Path) -> Path:
        """q_table_seed42.npy -> q_visits_seed42.npy (same folder)."""
        path = Path(path)
        name = path.name.replace("q_table", "q_visits", 1) if "q_table" in path.name else f"{path.stem}_visits.npy"
        return path.with_name(name)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.q)
        np.save(self.visits_path(path), self.visits)
        return path

    def load(self, path: str | Path) -> QLearningAgent:
        q = np.load(Path(path))
        if q.ndim != 2:
            raise ValueError(f"{path}: expected a 2-D Q-table, got shape {q.shape}")
        self.q = q.astype(np.float64)
        self.n_states, self.n_actions = q.shape
        vp = self.visits_path(path)
        if vp.exists():
            self.visits = np.load(vp)
        else:
            # Without visit counts every greedy action would be the AUTO fallback.
            warnings.warn(f"{vp} not found: greedy actions fall back to AUTO everywhere", stacklevel=2)
            self.visits = np.zeros_like(q, dtype=np.int64)
        if self.visits.shape != q.shape:
            raise ValueError(f"{vp}: visit table shape {self.visits.shape} != Q-table shape {q.shape}")
        return self

    def unvisited_state_share(self) -> float:
        """Share of states in which no action was ever updated."""
        return float((self.visits.sum(axis=1) == 0).mean())

    def as_policy(self) -> QPolicy:
        return QPolicy(self)


# ---------------------------------------------------------------------------------------
# Policy wrapper (viewer / evaluate() interface)
# ---------------------------------------------------------------------------------------
class QPolicy:
    """Greedy Q-table policy with ``reset(env, seed)`` and ``act(obs, env) -> int``."""

    def __init__(self, agent: QLearningAgent, discretiser: Discretiser | None = None) -> None:
        if agent.q.shape != (N_STATES, N_MODES):
            raise ValueError(
                f"Q-table shape {agent.q.shape} != {(N_STATES, N_MODES)}: retrain with the current state space"
            )
        self.agent = agent
        self.discretiser = discretiser or Discretiser()

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        return None

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int:
        return self.agent.act(self.discretiser.encode(env), greedy=True)


def load_q_policy(path: str | Path) -> QPolicy:
    """Viewer hook: greedy policy from a saved Q-table (results/models/q_table_*.npy)."""
    return QPolicy(QLearningAgent().load(path))


# ---------------------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------------------
def run_episode(
    env: FlexHomeEnv,
    agent: QLearningAgent,
    disc: Discretiser,
    *,
    learn: bool,
    reset_seed: int | None = None,
    options: dict[str, object] | None = None,
) -> float:
    """Play one day; learn=True: epsilon-greedy with updates, else greedy. Returns the return."""
    env.reset(seed=reset_seed, options=options)
    s = disc.encode(env)
    total = 0.0
    for _ in range(STEPS_PER_EPISODE):
        a = agent.act(s, greedy=not learn)
        _, r, terminated, truncated, _ = env.step(a)
        s_next = disc.encode(env)
        if learn:
            agent.update(s, a, r, s_next, terminated)
        total += r
        s = s_next
        if terminated or truncated:
            break
    return total


def greedy_net_cost(
    env: FlexHomeEnv, agent: QLearningAgent, disc: Discretiser, dates: Sequence[dt.date], start_soc: float = 0.5
) -> float:
    """Mean net cost per day (= -return) of the greedy policy on fixed dates."""
    costs = [
        -run_episode(env, agent, disc, learn=False, reset_seed=0, options={"date": d.isoformat(), "soc": start_soc})
        for d in dates
    ]
    return float(np.mean(costs))


@dataclass
class TrainResult:
    agent: QLearningAgent
    curve: list[tuple[int, float]]  # (episodes trained, val net cost EUR/day)
    seconds: float


def train(
    env: FlexHomeEnv,
    agent: QLearningAgent,
    n_episodes: int,
    *,
    eval_every: int = 0,
    eval_fn: Callable[[QLearningAgent], float] | None = None,
    on_eval: Callable[[int, float], None] | None = None,
    env_seed: int | None = None,
) -> TrainResult:
    """Train for ``n_episodes`` random days (env default random start SoC).

    Every ``eval_every`` episodes ``eval_fn(agent)`` is called (and passed to ``on_eval``).
    The env RNG is seeded once with ``env_seed`` at the first reset.
    """
    disc = Discretiser()
    curve: list[tuple[int, float]] = []
    t0 = time.perf_counter()
    for k in range(n_episodes):
        agent.start_episode(k)
        run_episode(env, agent, disc, learn=True, reset_seed=env_seed if k == 0 else None)
        if eval_fn is not None and eval_every > 0 and (k + 1) % eval_every == 0:
            value = eval_fn(agent)
            curve.append((k + 1, value))
            if on_eval is not None:
                on_eval(k + 1, value)
    return TrainResult(agent, curve, time.perf_counter() - t0)
