"""The poses of an evaluation's episodes in one file, to draw them later (`scripts/render_episodes.py`). Numpy only."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from dexjoco_env.version import checkout_state

if TYPE_CHECKING:
    from dexjoco_env.evaluation import EvaluationResult  # imports torch


@dataclass(frozen=True, slots=True)
class PoseRecord:
    task: str
    hand: str
    scene_seeds: tuple[int, ...]
    poses: tuple[NDArray[np.float32], ...]  # per scene (rows, pose dim): the reset pose, then one row per finite step
    dexjoco_env_head: str  # the commits that evaluated them; another one may build the scenes differently
    simulator_head: str


def save_poses(path: Path, result: "EvaluationResult", poses: Sequence[NDArray[np.float32]]) -> None:
    """`result` and `poses` as `evaluate_with_poses` returns them."""
    if len(poses) != len(result.episodes):
        raise ValueError(
            f"{len(poses)} pose arrays for {len(result.episodes)} episodes; they are from different evaluations."
        )
    code = checkout_state()
    with path.open("xb") as file:  # "x": never replace the poses of an earlier evaluation
        np.savez_compressed(
            file,
            task=np.array(result.task),
            hand=np.array(result.hand),
            scene_seeds=np.array([episode.scene.scene_seed for episode in result.episodes], dtype=np.int64),
            rows=np.array([len(rows) for rows in poses], dtype=np.int64),
            poses=np.concatenate(poses),
            dexjoco_env_head=np.array(code.head),
            simulator_head=np.array(code.simulator_head),
        )


def load_poses(path: Path) -> PoseRecord:
    with np.load(path, allow_pickle=False) as stored:
        ends = np.cumsum(stored["rows"])
        poses: NDArray[np.float32] = stored["poses"]
        return PoseRecord(
            task=str(stored["task"]),
            hand=str(stored["hand"]),
            scene_seeds=tuple(int(seed) for seed in stored["scene_seeds"]),
            poses=tuple(np.split(poses, ends[:-1])),
            dexjoco_env_head=str(stored["dexjoco_env_head"]),
            simulator_head=str(stored["simulator_head"]),
        )
