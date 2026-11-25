"""A simulation without mujoco that follows the worker protocol, for fast tests of everything around it."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from dexjoco_bench.simulation import SimStep, Simulation, SimulationDiverged
from dexjoco_bench.spec import TaskSpec

SCENE_SEED_ENTRY = 0
STEP_ENTRY = 1
FIRST_HAND_TARGET_ENTRY = 2
FIRST_TCP_DELTA_ENTRY = 3
FAKE_OBS_DIM = 4


class FakeSimulation:
    """Observation: [scene seed, episode step, first hand target, first TCP delta], as sent by the worker."""

    def __init__(self, spec: TaskSpec, success_step: int | None, nan_step: int | None) -> None:
        self.spec = spec
        self._success_step = success_step
        self._nan_step = nan_step
        self._seed = 0
        self._steps = 0

    def reset(self, scene_seed: int) -> NDArray[np.float64]:
        self._seed = scene_seed
        self._steps = 0
        return self._observation(np.zeros(2))

    def step(self, action: dict[str, NDArray[np.float64]]) -> SimStep:
        self._steps += 1
        if self._steps == self._nan_step:
            raise SimulationDiverged("fake non-finite state")
        right = action["right"]
        return SimStep(self._observation(np.array([right[6], right[0]])), self._steps == self._success_step)

    def _observation(self, command: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([self._seed, self._steps, *command], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class FakeFactory:
    spec: TaskSpec
    success_step: int | None = None
    nan_step: int | None = None

    def __call__(self) -> Simulation:
        return FakeSimulation(self.spec, self.success_step, self.nan_step)
