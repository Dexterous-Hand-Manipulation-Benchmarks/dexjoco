"""A simulation without mujoco that follows the worker protocol, for fast tests of everything around it."""

import os
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from dexjoco_bench.progress import ProgressSample
from dexjoco_bench.simulation import SimStep, Simulation, SimulationDiverged
from dexjoco_bench.spec import TaskSpec

SCENE_SEED_ENTRY = 0
STEP_ENTRY = 1
FIRST_HAND_TARGET_ENTRY = 2
FIRST_TCP_DELTA_ENTRY = 3
FAKE_OBS_DIM = 4
# Progress after step n: the distance falls and the food and the bucket rise with n; the food is in the bucket from
# step FOOD_IN_BUCKET_STEP on.
FAKE_START_DISTANCE = 10.0
FAKE_HEIGHT_PER_STEP = 0.1
FAKE_LIFT_PER_STEP = 0.01
FOOD_IN_BUCKET_STEP = 3
HANG_S = 3600.0  # "forever" for a test; the pool kills the worker
DIE_EXIT_CODE = 7


class FakeSimulation:
    """Observation: [scene seed, episode step, first hand target, first TCP delta], as sent by the worker."""

    def __init__(
        self,
        spec: TaskSpec,
        success_step: int | None,
        nan_step: int | None,
        hang_step: int | None,
        die_step: int | None,
    ) -> None:
        self.spec = spec
        self._success_step = success_step
        self._nan_step = nan_step
        self._hang_step = hang_step
        self._die_step = die_step
        self._seed = 0
        self._steps = 0

    def reset(self, scene_seed: int) -> NDArray[np.float64]:
        self._seed = scene_seed
        self._steps = 0
        return self._observation(np.zeros(2))

    def step(self, action: dict[str, NDArray[np.float64]]) -> SimStep:
        self._steps += 1
        if self._steps == self._die_step:
            os._exit(DIE_EXIT_CODE)  # the process vanishes without a reply, as a crashed simulator does
        if self._steps == self._hang_step:
            time.sleep(HANG_S)
        if self._steps == self._nan_step:
            raise SimulationDiverged("fake non-finite state")
        right = action["right"]
        progress = ProgressSample(
            hand_food_distance=FAKE_START_DISTANCE - self._steps,
            food_height=FAKE_HEIGHT_PER_STEP * self._steps,
            food_in_bucket=self._steps >= FOOD_IN_BUCKET_STEP,
            bucket_lift=FAKE_LIFT_PER_STEP * self._steps,
        )
        observation = self._observation(np.array([right[6], right[0]]))
        return SimStep(observation, self._steps == self._success_step, progress)

    def _observation(self, command: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([self._seed, self._steps, *command], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class FakeFactory:
    spec: TaskSpec
    success_step: int | None = None
    nan_step: int | None = None
    hang_step: int | None = None
    die_step: int | None = None

    def __call__(self) -> Simulation:
        return FakeSimulation(self.spec, self.success_step, self.nan_step, self.hang_step, self.die_step)
