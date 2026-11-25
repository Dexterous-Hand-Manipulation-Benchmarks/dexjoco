"""Typed view of the untyped upstream package (DexJoCo-X benchmark6 environments)."""

import importlib
from typing import Any, Protocol, cast

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

Observation = dict[str, Any]
Info = dict[str, Any]


class SimEnv(Protocol):
    observation_space: gym.spaces.Space[Any]

    def reset(self, *, seed: int | None = None) -> tuple[Observation, Info]: ...

    def step(self, action: NDArray[np.float64]) -> tuple[Observation, float, bool, bool, Info]: ...

    def hold_action(self) -> dict[str, NDArray[np.float64]]: ...


def make_upstream_env(task: str, hand: str, seed: int) -> SimEnv:
    """Upstream's headless, state-only environment; `seed` is the scene seed."""
    environments = importlib.import_module("dexjoco.benchmark6.environments")
    return cast(SimEnv, environments.make_env(task, hand, seed=seed, pixels=False))
