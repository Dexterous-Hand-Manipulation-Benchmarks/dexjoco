"""The reward is its own object, so a different reward is a different object and not a change to the simulation.

Stdlib and numpy only: the object is pickled to the workers, which evaluate it after each step.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class StepView:
    """What a reward or a diagnostic sees after one step."""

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


class ProgressDiagnostics(Protocol):
    """Per-episode progress measures that separate methods when nobody succeeds (interface only, not wired yet).

    A worker would call `reset` with each episode, `update` after each step and log `summary` when the episode ends.
    """

    def reset(self) -> None: ...

    def update(self, view: StepView) -> None: ...

    def summary(self) -> dict[str, float]: ...
