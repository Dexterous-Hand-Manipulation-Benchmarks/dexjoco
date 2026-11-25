"""Upstream's test scenes and policy seeds, checked against the formulas of its evaluation README."""

import pytest

from dexjoco_bench.eval_protocol import eval_scenes, load_protocol
from dexjoco_bench.simulation import MICROWAVE_COOK, PICK_BUCKET

# evaluation/README.md: scene seeds are 10_000_000 + task_index * 1000 + episode_index, policy seeds run 17 to 166.
SCENE_SEED_BASE = 10_000_000
SCENE_SEED_PER_TASK = 1_000
FIRST_POLICY_SEED = 17
EPISODES = 150


@pytest.mark.parametrize("task", [PICK_BUCKET, MICROWAVE_COOK])
def test_scenes_follow_the_formula_of_upstreams_readme(task: str) -> None:
    task_index = load_protocol().tasks.index(task)
    scenes = eval_scenes(task)
    assert [s.scene_seed for s in scenes] == [
        SCENE_SEED_BASE + task_index * SCENE_SEED_PER_TASK + i for i in range(EPISODES)
    ]
    assert [s.policy_seed for s in scenes] == [FIRST_POLICY_SEED + i for i in range(EPISODES)]


def test_an_unknown_task_names_the_tasks_there_are() -> None:
    with pytest.raises(ValueError, match="pick_bucket"):
        eval_scenes("juggling")
