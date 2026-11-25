"""What a task is: horizon, action and observation layout, seeds, end semantics. Stdlib and numpy only.

The spec is built next to the simulator and sent to the method side, which therefore never imports mujoco.
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

# The agent-facing action range per dimension; every action is clipped to it before it is rescaled.
ACTION_LIMIT = 1.0
TCP_DELTA_DIMS = 6  # translation (3) and rotation vector (3), as in upstream's action layout


class EndSemantics(Enum):
    """How an episode end is reported to the learner."""

    # First success is terminal (the task is over); the horizon is a time limit, so a learner without time in its
    # observation must bootstrap from `final_obs` there. DexMachina reports every end as terminal instead.
    SUCCESS_TERMINATES_HORIZON_TRUNCATES = "success_terminates_horizon_truncates"


@dataclass(frozen=True, slots=True)
class SideActionLayout:
    """The actions of one arm with its hand: 6 TCP deltas, then one absolute target per hand actuator."""

    side: str
    hand_actuators: tuple[str, ...]
    home: tuple[float, ...]
    ctrl_low: tuple[float, ...]
    ctrl_high: tuple[float, ...]

    @property
    def dim(self) -> int:
        return TCP_DELTA_DIMS + len(self.hand_actuators)

    @property
    def gain_up(self) -> NDArray[np.float64]:
        """Hand target change per unit of positive action: from home to the upper control limit."""
        return np.asarray(self.ctrl_high) - np.asarray(self.home)

    @property
    def gain_down(self) -> NDArray[np.float64]:
        """Hand target change per unit of negative action: from the lower control limit to home."""
        return np.asarray(self.home) - np.asarray(self.ctrl_low)

    @property
    def zero_width_sides(self) -> tuple[str, ...]:
        """Actuators whose home is at a control limit, so one half of their action range does nothing."""
        return tuple(
            f"{name}:{'up' if up == 0.0 else 'down'}"
            for name, up, down in zip(self.hand_actuators, self.gain_up, self.gain_down, strict=True)
            if up == 0.0 or down == 0.0
        )


@dataclass(frozen=True, slots=True)
class ActionLayout:
    """Flat agent action: the sides in order, each as in `SideActionLayout` (bimanual: right, then left)."""

    sides: tuple[SideActionLayout, ...]
    max_translation: float
    max_rotation: float

    @property
    def dim(self) -> int:
        return sum(side.dim for side in self.sides)

    @property
    def names(self) -> tuple[str, ...]:
        tcp = ("dx", "dy", "dz", "rx", "ry", "rz")
        return tuple(f"{side.side}/{name}" for side in self.sides for name in (*tcp, *side.hand_actuators))


@dataclass(frozen=True, slots=True)
class ObsBlock:
    name: str
    size: int
    privileged: bool


@dataclass(frozen=True, slots=True)
class ObservationLayout:
    """Flat observation: the blocks in order. Privileged blocks (object state) can be dropped as a unit."""

    blocks: tuple[ObsBlock, ...]
    # Which of upstream's 80 state entries the proprioceptive state block keeps (runtime.py masks(state=True)).
    state_mask: tuple[bool, ...]

    @property
    def dim(self) -> int:
        return sum(block.size for block in self.blocks)

    @property
    def proprioceptive_dim(self) -> int:
        return sum(block.size for block in self.blocks if not block.privileged)

    def slice_of(self, name: str) -> slice:
        start = 0
        for block in self.blocks:
            if block.name == name:
                return slice(start, start + block.size)
            start += block.size
        raise KeyError(f"No observation block named {name!r}; blocks are {[b.name for b in self.blocks]}.")


@dataclass(frozen=True, slots=True)
class SeedPolicy:
    """Scene seeds for training: a range disjoint from every range reserved for tests, smoke runs and demos."""

    excluded: tuple[tuple[int, int], ...]  # half-open [start, stop), merged and sorted
    train_start: int
    train_width: int

    def __post_init__(self) -> None:
        train_stop = self.train_start + self.train_width
        clashes = [r for r in self.excluded if r[0] < train_stop and self.train_start < r[1]]
        if clashes:
            raise ValueError(
                f"The training seed range [{self.train_start}, {train_stop}) overlaps the excluded ranges "
                f"{clashes}. Move train_start above or below them."
            )

    def scene_seed(self, run_seed: int, worker_id: int, episode: int) -> int:
        """The scene seed of one episode: fixed by (run seed, worker, episode counter), inside the training range.

        The sequence of scenes depends on the worker id, so a run with another `num_envs` sees other scenes.
        """
        draw = int(np.random.SeedSequence([run_seed, worker_id, episode]).generate_state(1, dtype=np.uint64)[0])
        return self.train_start + draw % self.train_width

    def is_excluded(self, seed: int) -> bool:
        return any(start <= seed < stop for start, stop in self.excluded)


@dataclass(frozen=True, slots=True)
class TaskSpec:
    task: str
    hand: str
    horizon: int
    control_dt: float
    gamma: float
    end_semantics: EndSemantics
    action: ActionLayout
    observation: ObservationLayout
    seeds: SeedPolicy
