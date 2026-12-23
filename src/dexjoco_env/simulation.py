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


@dataclass(frozen=True, slots=True)
class SimState:
    """What `MujocoSimulation.restore` needs to continue a scene bitwise from a step.

    The fields are those before the step's last physics substep, not after it: after `mj_step` the body poses and the
    contacts still belong to the start of the substep, and upstream's controller and success test read them. Restoring
    the fields and repeating that substep brings them back; recomputing them for the new positions does not.
    """

    fields: dict[str, NDArray[np.float64]]  # by name of `mujoco_sim.SIMULATION_STATE_FIELDS`
    time: float
    env_step: int  # upstream's step count; the worker counts the episode length itself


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

    def pose(self) -> NDArray[np.float64]:
        """What a renderer needs to draw the current state; it does not determine how the simulation continues."""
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

    def __call__(self) -> Simulation:
        from dexjoco_env.mujoco_sim import MujocoSimulation  # noqa: PLC0415  (mujoco is not in the method's env)

        return MujocoSimulation(self.task, self.hand)
