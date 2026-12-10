"""A simulation without mujoco that follows the worker protocol, for fast tests of everything around it."""

import os
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from dexjoco_env.progress import ProgressSample
from dexjoco_env.simulation import NativeAction, SimStep, Simulation, SimulationDiverged
from dexjoco_env.spec import (
    ActionLayout,
    Aggregate,
    EndSemantics,
    ObsBlock,
    ObservationLayout,
    ProgressMeasure,
    SeedPolicy,
    SideActionLayout,
    TaskSpec,
)

SCENE_SEED_ENTRY = 0
STEP_ENTRY = 1
FIRST_HAND_TARGET_ENTRY = 2
FIRST_TCP_DELTA_ENTRY = 3
FAKE_OBS_DIM = 4
WRIST_FOOD_DISTANCE = "min_wrist_food_distance"
FOOD_RISE = "max_food_rise"
HAND_FOOD_CONTACT = "hand_food_contact"
FOOD_IN_BUCKET = "food_in_bucket"
BUCKET_LIFT = "max_bucket_lift"
FAKE_MEASURES = (
    ProgressMeasure(WRIST_FOOD_DISTANCE, Aggregate.MIN),
    ProgressMeasure(FOOD_RISE, Aggregate.MAX),
    ProgressMeasure(HAND_FOOD_CONTACT, Aggregate.MAX),
    ProgressMeasure(FOOD_IN_BUCKET, Aggregate.MAX),
    ProgressMeasure(BUCKET_LIFT, Aggregate.MAX),
)
# Progress after step n: the distance falls and the food and the bucket rise with n; the hand touches the food from
# step HAND_FOOD_CONTACT_STEP on and the food is in the bucket from step FOOD_IN_BUCKET_STEP on.
FAKE_START_DISTANCE = 10.0
FAKE_RISE_PER_STEP = 0.1
HAND_FOOD_CONTACT_STEP = 2
FAKE_LIFT_PER_STEP = 0.01
FOOD_IN_BUCKET_STEP = 3
HANG_S = 3600.0  # "forever" for a test; the pool kills the worker
DIE_EXIT_CODE = 7

FAKE_HORIZON = 5
FAKE_FRAME_HEIGHT = 4
FAKE_FRAME_WIDTH = 6
FAKE_TRAIN_START = 1_000
FAKE_TRAIN_WIDTH = 1_000_000
FAKE_EXCLUDED = ((0, 500), (2_000_000, 2_000_150))
FAKE_MAX_TRANSLATION = 0.02
FAKE_MAX_ROTATION = 0.03
FAKE_GAMMA = 0.99


def fake_spec(
    home: tuple[float, ...] = (0.5, 0.0, -0.25),
    low: tuple[float, ...] = (0.0, -1.0, -1.0),
    high: tuple[float, ...] = (1.0, 1.0, 0.75),
    horizon: int = FAKE_HORIZON,
) -> TaskSpec:
    side = SideActionLayout("right", ("a", "b", "c"), home, low, high)
    return TaskSpec(
        task="fake",
        hand="fake",
        horizon=horizon,
        control_dt=0.05,
        gamma=FAKE_GAMMA,
        end_semantics=EndSemantics.SUCCESS_TERMINATES_HORIZON_TRUNCATES,
        action=ActionLayout((side,), FAKE_MAX_TRANSLATION, FAKE_MAX_ROTATION),
        observation=ObservationLayout((ObsBlock("state", FAKE_OBS_DIM, privileged=False),), state_mask=(True,)),
        progress=FAKE_MEASURES,
        seeds=SeedPolicy(FAKE_EXCLUDED, FAKE_TRAIN_START, FAKE_TRAIN_WIDTH),
    )


class FakeSimulation:
    """Observation: [scene seed, episode step, first hand target, first TCP delta], as sent by the worker."""

    def __init__(
        self,
        spec: TaskSpec,
        success_step: int | None,
        nan_step: int | None,
        hang_step: int | None,
        die_step: int | None,
        success_step_spread: int,
    ) -> None:
        self.spec = spec
        self._first_success_step = success_step
        self._spread = success_step_spread
        self._success_step = success_step
        self._nan_step = nan_step
        self._hang_step = hang_step
        self._die_step = die_step
        self._seed = 0
        self._steps = 0

    def reset(self, scene_seed: int) -> NDArray[np.float64]:
        self._seed = scene_seed
        self._steps = 0
        if self._first_success_step is not None:
            self._success_step = self._first_success_step + scene_seed % (self._spread + 1)
        return self._observation(np.zeros(2))

    def step(self, action: NativeAction) -> SimStep:
        self._steps += 1
        if self._steps == self._die_step:
            os._exit(DIE_EXIT_CODE)  # the process vanishes without a reply, as a crashed simulator does
        if self._steps == self._hang_step:
            time.sleep(HANG_S)
        if self._steps == self._nan_step:
            raise SimulationDiverged("fake non-finite state")
        right = action[0]
        observation = self._observation(np.array([right[6], right[0]]))
        return SimStep(observation, self._steps == self._success_step, self.progress())

    def progress(self) -> ProgressSample:
        return (
            FAKE_START_DISTANCE - self._steps,
            FAKE_RISE_PER_STEP * self._steps,
            float(self._steps >= HAND_FOOD_CONTACT_STEP),
            float(self._steps >= FOOD_IN_BUCKET_STEP),
            FAKE_LIFT_PER_STEP * self._steps,
        )

    def render(self) -> NDArray[np.uint8]:
        return np.full((FAKE_FRAME_HEIGHT, FAKE_FRAME_WIDTH, 3), self._steps, dtype=np.uint8)

    def _observation(self, command: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([self._seed, self._steps, *command], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class FakeFactory:
    spec: TaskSpec
    success_step: int | None = None
    nan_step: int | None = None
    hang_step: int | None = None
    die_step: int | None = None
    # Episodes succeed at `success_step + scene seed % (spread + 1)`, so that envs finish at different times.
    success_step_spread: int = 0

    def __call__(self) -> Simulation:
        return FakeSimulation(
            self.spec, self.success_step, self.nan_step, self.hang_step, self.die_step, self.success_step_spread
        )
