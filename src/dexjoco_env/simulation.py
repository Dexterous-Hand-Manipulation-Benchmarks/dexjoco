"""The simulator as the worker sees it. Stdlib and numpy only."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from dexjoco_env.progress import ProgressSample
from dexjoco_env.spec import TaskSpec

# One upstream action per side, in the order of `ActionLayout.sides`.
NativeAction = tuple[NDArray[np.float64], ...]


class SimulationDiverged(Exception):
    """The simulation produced a non-finite state; the episode cannot continue."""


@dataclass(frozen=True, slots=True)
class SimStep:
    observation: NDArray[np.float64]
    success: bool
    progress: ProgressSample


class Simulation(Protocol):
    @property
    def spec(self) -> TaskSpec: ...

    def reset(self, scene_seed: int) -> NDArray[np.float64]: ...

    def step(self, action: NativeAction) -> SimStep:
        """Raises `SimulationDiverged` when the state becomes non-finite."""
        ...

    def progress(self) -> ProgressSample:
        """The progress sample of the current state (after `reset`, that of the reset state)."""
        ...

    def render(self) -> NDArray[np.uint8]:
        """The current state as an RGB image (height, width, 3); only a simulation built with `render=True` has one."""
        ...


SimulationFactory = Callable[[], Simulation]

# The upstream tasks with an observation layout (`upstream_tasks.py`) and the hand they are built for.
PICK_BUCKET = "pick_bucket"
MICROWAVE_COOK = "bimanual_microwave_cook"
INSPIRE = "inspire"


@dataclass(frozen=True, slots=True)
class UpstreamFactory:
    """Builds the real DexJoCo-X simulation inside the worker, which runs in the environment that has mujoco."""

    task: str
    hand: str
    # Upstream renders cameras only in its pixel mode, which also renders them at every step; so only videos ask for it.
    render: bool = False

    def __call__(self) -> Simulation:
        from dexjoco_env.mujoco_sim import MujocoSimulation  # noqa: PLC0415  (mujoco is not in the method's env)

        return MujocoSimulation(self.task, self.hand, self.render)
