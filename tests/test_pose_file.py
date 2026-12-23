"""The file with the poses of an evaluation; no simulation and no pool."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from dexjoco_env.eval_protocol import EvalScene
from dexjoco_env.evaluation import EpisodeResult, EvaluationResult
from dexjoco_env.messages import EndCause
from dexjoco_env.pose_file import load_poses, save_poses
from dexjoco_env.version import checkout_state

TASK, HAND = "pick_bucket", "inspire"
EPISODES = 12  # more than ten: sorted by name, "10" comes before "2"
LARGEST_SEED = 2**32 - 1  # of numpy; does not fit into int32 and not exactly into float32
POSE_DIM = 5

Poses = tuple[NDArray[np.float32], ...]


def result_and_poses() -> tuple[EvaluationResult, Poses]:
    """Episodes of different lengths, down to the reset pose alone, in an order that is not that of the seeds."""
    rng = np.random.default_rng(0)
    seeds = [LARGEST_SEED - 7 * index for index in range(EPISODES)]
    lengths = [(5 * index) % EPISODES for index in range(EPISODES)]
    episodes = tuple(
        EpisodeResult(EvalScene(seed, 0), False, steps, None, 0.0, EndCause.HORIZON, {})
        for seed, steps in zip(seeds, lengths, strict=True)
    )
    poses = tuple(rng.standard_normal((steps + 1, POSE_DIM)).astype(np.float32) for steps in lengths)
    return EvaluationResult(TASK, HAND, episodes), poses


def test_saved_poses_load_exactly_with_their_task_hand_scene_seeds_and_commits(tmp_path: Path) -> None:
    result, poses = result_and_poses()
    save_poses(tmp_path / "poses.npz", result, poses)
    record = load_poses(tmp_path / "poses.npz")
    assert (record.task, record.hand) == (TASK, HAND)
    checkout = checkout_state()
    assert (record.dexjoco_env_head, record.simulator_head) == (checkout.head, checkout.simulator_head)
    assert record.scene_seeds == tuple(episode.scene.scene_seed for episode in result.episodes)
    assert all(type(seed) is int for seed in record.scene_seeds)
    assert isinstance(record.poses, tuple) and len(record.poses) == EPISODES
    for loaded, saved in zip(record.poses, poses, strict=True):
        assert loaded.dtype == np.float32 and np.array_equal(loaded, saved)


@pytest.mark.parametrize("name", ["poses.npz", "poses"])  # numpy appends .npz to a name without it
def test_an_existing_file_is_never_overwritten(tmp_path: Path, name: str) -> None:
    result, poses = result_and_poses()
    save_poses(tmp_path / name, result, poses)
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(FileExistsError):
        save_poses(tmp_path / name, result, tuple(rows + 1.0 for rows in poses))
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("count", [0, EPISODES - 1, EPISODES + 1])
def test_poses_of_another_number_of_episodes_are_refused_and_leave_no_file(tmp_path: Path, count: int) -> None:
    result, poses = result_and_poses()
    with pytest.raises(ValueError):
        save_poses(tmp_path / "poses.npz", result, (*poses, poses[0])[:count])
    assert list(tmp_path.iterdir()) == []


def test_a_file_with_pickled_objects_is_not_loaded(tmp_path: Path) -> None:
    save_poses(tmp_path / "poses.npz", *result_and_poses())
    with np.load(tmp_path / "poses.npz", allow_pickle=False) as saved:  # so the file itself holds no objects
        arrays = {name: np.asarray(saved[name]) for name in saved.files}
    objects = {name: np.array(values, dtype=object) for name, values in arrays.items()}
    np.savez(tmp_path / "objects.npz", **objects)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="allow_pickle"):
        load_poses(tmp_path / "objects.npz")


def test_the_pose_file_module_loads_neither_torch_nor_mujoco() -> None:
    """A drawing script reads the file in the simulator's environment."""
    code = "import sys, dexjoco_env.pose_file; print(sorted({'torch', 'mujoco'} & set(sys.modules)))"
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"
