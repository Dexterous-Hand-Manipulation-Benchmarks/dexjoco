"""What the method side and a worker send each other. Stdlib and numpy only.

Arrays travel as raw float32 bytes, not as pickled arrays: the two sides run different numpy versions.
"""

from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np
from numpy.typing import NDArray

from dexjoco_env.progress import EpisodeProgress, ProgressSample
from dexjoco_env.reward import Reward
from dexjoco_env.simulation import SimulationFactory

WIRE_DTYPE = np.float32


class Command(Enum):
    RESET = "reset"
    RESET_TO_SCENE = "reset_to_scene"  # payload: the scene seed
    STEP = "step"
    CLOSE = "close"


class EndCause(IntEnum):
    NONE = 0
    SUCCESS = 1
    HORIZON = 2
    NAN = 3  # the simulation produced a non-finite state


@dataclass(frozen=True, slots=True)
class WorkerJob:
    factory: SimulationFactory
    reward: Reward
    worker_id: int
    run_seed: int
    record_poses: bool = False


@dataclass(frozen=True, slots=True)
class StepReply:
    """One env's step. After an end the observation is already the new episode's (same-step autoreset)."""

    observation: bytes
    final_observation: bytes | None  # the ended episode's last observation; None while the episode goes on
    reward: float
    cause: EndCause
    episode_length: int  # of the ended episode; 0 while it goes on
    progress: EpisodeProgress | None  # of the ended episode; None while it goes on
    # For rewards computed outside the env: the sample after this step (None when the simulation diverged, no sample
    # exists), and the sample of the state the returned observation shows (after an end, the new episode's reset state)
    step_progress: ProgressSample | None
    obs_progress: ProgressSample
    # The pose after this step, before the autoreset; None when poses are not recorded or the simulation diverged
    pose: bytes | None = None


@dataclass(frozen=True, slots=True)
class ResetReply:
    observation: bytes
    progress: ProgressSample  # of the reset state
    pose: bytes | None = None  # of the reset state; None when poses are not recorded


def to_wire(array: NDArray[np.float64]) -> bytes:
    return array.astype(WIRE_DTYPE).tobytes()


def from_wire(payload: bytes) -> NDArray[np.float32]:
    return np.frombuffer(payload, dtype=WIRE_DTYPE)
