"""Upstream's test scenes and policy seeds, checked against the formulas of its evaluation README."""

import pytest

from dexjoco_bench.eval_protocol import (
    SMOKE_SEEDS_PER_TASK,
    VALIDATION_SEEDS_PER_TASK,
    eval_scenes,
    load_protocol,
    validation_scenes,
    validation_seed_range,
)
from dexjoco_bench.simulation import MICROWAVE_COOK, PICK_BUCKET
from dexjoco_bench.spec import SeedPolicy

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


def test_validation_scenes_are_fixed_distinct_and_independent_of_how_many_are_asked_for() -> None:
    first = validation_scenes(PICK_BUCKET, 5)
    assert validation_scenes(PICK_BUCKET, 50)[:5] == first
    assert len({scene.scene_seed for scene in validation_scenes(PICK_BUCKET, 50)}) == 50


def test_validation_scenes_of_different_tasks_do_not_share_seeds() -> None:
    protocol = load_protocol()
    seeds = [
        scene.scene_seed for task in protocol.tasks for scene in validation_scenes(task, VALIDATION_SEEDS_PER_TASK)
    ]
    assert len(set(seeds)) == len(seeds)
    assert (min(seeds), max(seeds) + 1) == validation_seed_range()


def test_validation_seeds_are_no_test_or_smoke_seed() -> None:
    """SeedPolicy refuses a seed range that overlaps an excluded range: the validation range is used as one here."""
    protocol = load_protocol()
    test_seeds = [(seed, seed + 1) for seeds in protocol.test_scene_seeds.values() for seed in seeds]
    smoke = (protocol.smoke_seed_base, protocol.smoke_seed_base + SMOKE_SEEDS_PER_TASK * len(protocol.tasks))
    start, stop = validation_seed_range()
    policy = SeedPolicy((*test_seeds, smoke), train_start=start, train_width=stop - start)
    assert not any(policy.is_excluded(scene.scene_seed) for scene in validation_scenes(PICK_BUCKET, 50))


def test_too_many_validation_scenes_and_unknown_tasks_are_refused() -> None:
    with pytest.raises(ValueError, match="1 to 1000 per task"):
        validation_scenes(PICK_BUCKET, VALIDATION_SEEDS_PER_TASK + 1)
    with pytest.raises(ValueError, match="no task 'nope'"):
        validation_scenes("nope", 5)
