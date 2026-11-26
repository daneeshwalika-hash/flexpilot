"""Gymnasium environment and device models."""

import gymnasium as gym

from flexpilot.env.flex_home_env import FlexHomeEnv
from flexpilot.env.wrappers import FlattenEVAction

if "FlexHomeEnv-v0" not in gym.registry:
    gym.register(id="FlexHomeEnv-v0", entry_point="flexpilot.env.flex_home_env:FlexHomeEnv")

__all__ = ["FlattenEVAction", "FlexHomeEnv"]
