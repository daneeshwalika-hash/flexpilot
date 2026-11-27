"""Behaviour cloning (Verhaltensklonung) of the LP optimum into a PPO policy.

The LP optimum is continuous (any battery energy), the agent only has 5 modes. The *mode expert*
translates the LP into modes: at every hour it tries all 5 modes on a copy of the battery and
picks the mode whose next SoC is closest to the LP's planned next SoC (ties: AUTO, SAVE_PV, HOLD,
GRID_HALF, GRID_FULL). The env is stepped with that mode, so the expert states are the ones the
env really produces. The expert may use perfect foresight (LP) - the cloned PPO policy only sees
its normal observation.

``build_dataset`` records (obs, expert action, reward, done, discounted Monte-Carlo return) over
random train episodes; ``pretrain`` fits the PPO actor (cross-entropy) and critic (MSE on the MC
returns) of an SB3 ``PPO`` model with the same architecture as ``train_ppo``.

Layer B (battery + EV): the action is ``[battery mode, EV mode]`` (``MultiDiscrete([5, 3])``, the 15 actions of
``FlattenEVAction``). ``expert_action_b`` picks the action whose next (battery SoC, EV SoC) is closest to the LP's next
state, with the distance measured in kWh (|battery energy difference| + |EV energy difference|); ties: EV OFF before
PV_ONLY before FAST, then the Layer A battery order. The Layer A functions are untouched.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from stable_baselines3 import PPO

from flexpilot.agents.shield import EVSafetyShield
from flexpilot.baselines.lp_optimum import solve_env_day
from flexpilot.config import HouseholdConfig
from flexpilot.env import FlexHomeEnv
from flexpilot.env.flex_home_env import EVMode, Mode, mode_request
from flexpilot.env.safety import clip_battery_energy

# Tie-break order of the mode expert (first wins among modes with equal next-SoC distance).
TIE_BREAK: tuple[Mode, ...] = (Mode.AUTO, Mode.SAVE_PV, Mode.HOLD, Mode.GRID_HALF, Mode.GRID_FULL)
SOC_TIE_TOL = 1e-6  # distances closer than this count as equal


def next_soc_of_mode(mode: Mode, env: FlexHomeEnv) -> float:
    """SoC after playing ``mode`` in the env's current hour (pure: the env is not changed)."""
    now = env.current_inputs()
    request = mode_request(mode, now["pv_kw"], now["load_kw"], env.battery.max_power_kw)
    battery = dataclasses.replace(env.battery)  # copy of the battery only
    energy, _ = clip_battery_energy(request, battery, battery.soc)
    return battery.apply(energy)[2]


def expert_mode(env: FlexHomeEnv, lp_next_soc: float) -> int:
    """Mode whose next SoC is closest to ``lp_next_soc`` (ties by ``TIE_BREAK`` order)."""
    best_mode, best_dist = TIE_BREAK[0], float("inf")
    for mode in TIE_BREAK:
        dist = abs(next_soc_of_mode(mode, env) - lp_next_soc)
        if dist < best_dist - SOC_TIE_TOL:
            best_mode, best_dist = mode, dist
    return int(best_mode)


# Layer B tie-break: EV mode first (OFF, PV_ONLY, FAST), then the battery order of Layer A.
TIE_BREAK_B: tuple[tuple[Mode, EVMode], ...] = tuple((b, e) for e in EVMode for b in TIE_BREAK)


def next_state_b(battery_mode: Mode, ev_mode: EVMode, env: FlexHomeEnv) -> tuple[float, float]:
    """(battery SoC, EV SoC) after playing the action in the env's current hour (pure: the env is not changed)."""
    now = env.current_inputs()
    request = mode_request(battery_mode, now["pv_kw"], now["load_kw"], env.battery.max_power_kw)
    battery = dataclasses.replace(env.battery)
    energy, _ = clip_battery_energy(request, battery, battery.soc)
    _, grid_side, soc = battery.apply(energy)
    ev, day = env.cfg.ev, env.ev_schedule
    ev_kwh, _ = env._ev_charge(now["pv_kw"], now["load_kw"], grid_side, int(ev_mode), None)
    ev_soc = min(env.ev_soc + ev.charging_efficiency * ev_kwh / ev.capacity_kwh, ev.soc_max)
    if day.has_trip and env.t + 1 == day.arrival_hour:  # the trip energy is subtracted on arrival
        ev_soc -= min(day.trip_kwh, (ev_soc - ev.soc_min) * ev.capacity_kwh) / ev.capacity_kwh
    return soc, ev_soc


def expert_action_b(env: FlexHomeEnv, lp_battery_soc: float, lp_ev_soc: float) -> npt.NDArray[np.int64]:
    """Layer B action ``[battery mode, EV mode]`` closest (in kWh) to the LP's next battery and EV SoC."""
    cap_b, cap_ev = env.battery.capacity_kwh, env.cfg.ev.capacity_kwh
    best, best_dist = TIE_BREAK_B[0], float("inf")
    for battery_mode, ev_mode in TIE_BREAK_B:
        soc, ev_soc = next_state_b(battery_mode, ev_mode, env)
        dist = abs(soc - lp_battery_soc) * cap_b + abs(ev_soc - lp_ev_soc) * cap_ev
        if dist < best_dist - SOC_TIE_TOL:
            best, best_dist = (battery_mode, ev_mode), dist
    return np.array([int(best[0]), int(best[1])], dtype=np.int64)


class ModeExpertPolicy:
    """The LP optimum mapped to the discrete modes (viewer / ``evaluate`` policy interface).

    Layer A: returns the battery mode (int). Layer B: returns ``[battery mode, EV mode]``.
    """

    def __init__(self, cfg: HouseholdConfig | None = None) -> None:
        self.cfg = cfg
        self._lp_soc: npt.NDArray[np.float64] = np.zeros(0)
        self._lp_ev_soc: npt.NDArray[np.float64] | None = None

    def reset(self, env: FlexHomeEnv, seed: int) -> None:
        """Solve the LP for the episode day from the env's current SoC (and EV SoC in Layer B)."""
        schedule = solve_env_day(env).schedule
        self._lp_soc = schedule["soc"].to_numpy()
        self._lp_ev_soc = schedule["ev_soc"].to_numpy() if env.ev_enabled else None

    def act(self, obs: npt.NDArray[np.float32] | None, env: FlexHomeEnv) -> int | npt.NDArray[np.int64]:
        if self._lp_ev_soc is not None:
            return expert_action_b(env, float(self._lp_soc[env.t]), float(self._lp_ev_soc[env.t]))
        return expert_mode(env, float(self._lp_soc[env.t]))


# ---------------------------------------------------------------------------------------
# Expert dataset
# ---------------------------------------------------------------------------------------
def discounted_returns(rewards: npt.NDArray[np.float64], gamma: float) -> npt.NDArray[np.float64]:
    """Monte-Carlo return G_t = sum_k gamma^k r_{t+k} of one finished episode."""
    out = np.zeros_like(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running
        out[t] = running
    return out


def build_dataset(
    env: FlexHomeEnv,
    n_episodes: int,
    gamma: float,
    seed: int,
    on_progress: Callable[[int], None] | None = None,
    shielded_expert: bool = False,
) -> dict[str, npt.NDArray[Any]]:
    """Play ``n_episodes`` episodes with the mode expert from the env's normal reset (random day and start SoC).

    ``shielded_expert`` (Layer B): the expert runs behind the ``EVSafetyShield`` and the dataset stores the action that was
    actually executed (after the shield), so the student never clones a missed EV departure.

    Returns arrays ``obs`` (N, obs), ``action`` (N,), ``reward``, ``done``, ``mc_return`` (N,) and
    ``episode`` (N,), with N = 24 * n_episodes.
    """
    policy: Any = ModeExpertPolicy(env.cfg)
    if shielded_expert:
        policy = EVSafetyShield(policy, env.cfg)
    cols: dict[str, list[Any]] = {k: [] for k in ("obs", "action", "reward", "done", "mc_return", "episode")}
    obs, _ = env.reset(seed=seed)
    for ep in range(n_episodes):
        if ep > 0:
            obs, _ = env.reset()
        policy.reset(env, seed)
        rewards: list[float] = []
        done = False
        while not done:
            action = policy.act(obs, env)
            cols["obs"].append(obs)
            cols["action"].append(np.asarray(action))
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            rewards.append(reward)
            cols["reward"].append(reward)
            cols["done"].append(done)
            cols["episode"].append(ep)
        cols["mc_return"].extend(discounted_returns(np.asarray(rewards), gamma))
        if on_progress is not None:
            on_progress(ep + 1)
    return {
        "obs": np.asarray(cols["obs"], dtype=np.float32),
        "action": np.asarray(cols["action"], dtype=np.int64),
        "reward": np.asarray(cols["reward"], dtype=np.float32),
        "done": np.asarray(cols["done"], dtype=bool),
        "mc_return": np.asarray(cols["mc_return"], dtype=np.float32),
        "episode": np.asarray(cols["episode"], dtype=np.int64),
    }


def save_dataset(data: dict[str, npt.NDArray[Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load_dataset(path: Path) -> dict[str, npt.NDArray[Any]]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


# ---------------------------------------------------------------------------------------
# Pretraining
# ---------------------------------------------------------------------------------------
@dataclass
class EpochLog:
    epoch: int
    train_loss: float  # cross-entropy + value MSE
    train_ce: float
    train_mse: float
    train_acc: float
    hold_loss: float
    hold_ce: float
    hold_mse: float
    hold_acc: float


def split_by_episode(
    n_samples: int, episodes: npt.NDArray[np.int64], holdout_frac: float, seed: int
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Train / holdout sample indices; whole episodes go to one side (no leakage inside a day)."""
    rng = np.random.default_rng(seed)
    ids = np.unique(episodes)
    n_hold = max(int(round(holdout_frac * len(ids))), 1) if len(ids) > 1 else 0
    hold_ids = rng.choice(ids, size=n_hold, replace=False)
    is_hold = np.isin(episodes, hold_ids)
    assert len(episodes) == n_samples
    return np.flatnonzero(~is_hold), np.flatnonzero(is_hold)


def _batch_losses(
    model: PPO, obs: torch.Tensor, actions: torch.Tensor, returns: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(cross-entropy of expert actions, value MSE, number correct) for a batch.

    For a MultiDiscrete policy (Layer B) ``log_prob`` is the SUM of the per-component log-probabilities, so the loss is
    the sum of the two cross-entropies; a sample counts as correct only if ALL components match.
    """
    values, log_prob, _ = model.policy.evaluate_actions(obs, actions)
    ce = -log_prob.mean()
    mse = torch.mean((values.flatten() - returns) ** 2)
    with torch.no_grad():
        hit = model.policy.get_distribution(obs).mode() == actions
        correct = (hit.all(dim=1) if hit.ndim > 1 else hit).sum()
    return ce, mse, correct


def _evaluate(
    model: PPO, obs: torch.Tensor, actions: torch.Tensor, returns: torch.Tensor
) -> tuple[float, float, float]:
    with torch.no_grad():
        ce, mse, correct = _batch_losses(model, obs, actions, returns)
    return float(ce), float(mse), float(correct) / len(actions)


def pretrain(
    model: PPO,
    data: dict[str, npt.NDArray[Any]],
    *,
    lr: float,
    batch_size: int,
    max_epochs: int,
    holdout_frac: float,
    patience: int,
    seed: int,
    on_epoch: Callable[[EpochLog], None] | None = None,
) -> list[EpochLog]:
    """Fit actor (cross-entropy) and critic (MSE on MC returns) of ``model.policy`` at the same time.

    Adam with ``lr``, mini-batches of ``batch_size``, up to ``max_epochs``; the epoch with the
    lowest holdout cross-entropy is restored at the end (early stopping after ``patience``
    epochs without improvement). Returns the per-epoch log.
    """
    obs = torch.as_tensor(data["obs"], dtype=torch.float32)
    actions = torch.as_tensor(data["action"], dtype=torch.long)
    returns = torch.as_tensor(data["mc_return"], dtype=torch.float32)
    tr_idx, ho_idx = split_by_episode(len(obs), data["episode"], holdout_frac, seed)
    tr = (obs[tr_idx], actions[tr_idx], returns[tr_idx])
    ho = (obs[ho_idx], actions[ho_idx], returns[ho_idx]) if len(ho_idx) else tr
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.policy.parameters(), lr=lr)
    model.policy.set_training_mode(True)

    log: list[EpochLog] = []
    best_ce, best_state, stale = float("inf"), copy.deepcopy(model.policy.state_dict()), 0
    for epoch in range(1, max_epochs + 1):
        perm = torch.randperm(len(tr[0]), generator=gen)
        for start in range(0, len(perm), batch_size):
            b = perm[start : start + batch_size]
            ce, mse, _ = _batch_losses(model, tr[0][b], tr[1][b], tr[2][b])
            opt.zero_grad()
            (ce + mse).backward()
            opt.step()
        tr_ce, tr_mse, tr_acc = _evaluate(model, *tr)
        ho_ce, ho_mse, ho_acc = _evaluate(model, *ho)
        entry = EpochLog(epoch, tr_ce + tr_mse, tr_ce, tr_mse, tr_acc, ho_ce + ho_mse, ho_ce, ho_mse, ho_acc)
        log.append(entry)
        if on_epoch is not None:
            on_epoch(entry)
        if ho_ce < best_ce - 1e-6:
            best_ce, best_state, stale = ho_ce, copy.deepcopy(model.policy.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.policy.load_state_dict(best_state)
    model.policy.set_training_mode(False)
    return log


def policy_accuracy(model: PPO, data: dict[str, npt.NDArray[Any]]) -> float:
    """Share of samples on which the deterministic policy picks the expert action."""
    actions, _ = model.predict(data["obs"], deterministic=True)
    hit = actions == data["action"]
    return float(np.mean(hit.all(axis=1) if hit.ndim > 1 else hit))
