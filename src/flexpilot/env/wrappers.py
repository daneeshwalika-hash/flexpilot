"""Gymnasium wrappers for FlexHomeEnv."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium import spaces

from flexpilot.env.flex_home_env import N_EV_MODES, N_MODES


class FlattenEVAction(gym.ActionWrapper[npt.NDArray[np.float32], int, npt.NDArray[np.int64]]):
    """Layer B: ``Discrete(15)`` <-> ``MultiDiscrete([5, 3])`` (for DQN and behaviour cloning).

    action = battery_mode * 3 + ev_mode, e.g. 7 = (battery 2 SAVE_PV, EV 1 PV_ONLY).
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        if not (
            isinstance(env.action_space, spaces.MultiDiscrete) and list(env.action_space.nvec) == [N_MODES, N_EV_MODES]
        ):
            raise ValueError("FlattenEVAction needs a Layer B env (action space MultiDiscrete([5, 3]))")
        self.action_space = spaces.Discrete(N_MODES * N_EV_MODES)

    def action(self, action: int) -> npt.NDArray[np.int64]:
        return np.array(divmod(int(action), N_EV_MODES), dtype=np.int64)

    def reverse_action(self, action: npt.NDArray[np.int64]) -> int:
        battery, ev = (int(a) for a in action)
        return battery * N_EV_MODES + ev
