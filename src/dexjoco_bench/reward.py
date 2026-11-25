"""The reward is its own object, so a different reward is a different object and not a change to the simulation.

Stdlib and numpy only: the object is pickled to the workers, which evaluate it after each step. A worker runs in
the simulator's environment, which has this package but not the method's code, so a reward must be a class of this
module (or another installed module); a class defined in a training script cannot be unpickled there.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class StepView:
    """What a reward sees after one step."""

    observation: NDArray[np.float64]  # the spec's flat observation, privileged blocks included
    success: bool
    step: int  # steps taken in this episode, counting this one


class Reward(Protocol):
    def __call__(self, view: StepView) -> float: ...


@dataclass(frozen=True, slots=True)
class SuccessReward:
    """Upstream's reward: 1 on the step the task succeeds, 0 otherwise."""

    def __call__(self, view: StepView) -> float:
        return 1.0 if view.success else 0.0
