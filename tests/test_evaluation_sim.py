"""Evaluation and the floor policy on the real simulation (pick bucket, Inspire)."""

import math
import sys

import pytest

from dexjoco_bench.action_map import home_action
from dexjoco_bench.eval_protocol import eval_scenes
from dexjoco_bench.evaluation import EvaluationResult, constant_policy, evaluate
from dexjoco_bench.messages import EndCause
from dexjoco_bench.pool import DexJocoVecEnv
from dexjoco_bench.simulation import UpstreamFactory

pytestmark = pytest.mark.sim

TASK, HAND = "pick_bucket", "inspire"
FIRST_TEST_SEED = 10_004_000  # evaluation/README.md: 10_000_000 + task index 4 * 1000
MAX_PLAUSIBLE_DISTANCE = 2.0  # metres; the whole workspace is well inside
MAX_PLAUSIBLE_HEIGHT = 3.0
RESTING_LIFT_BOUND = 0.01  # metres; a hand that does not move lifts nothing


def floor_result(scenes: int, workers: int) -> EvaluationResult:
    env = DexJocoVecEnv(UpstreamFactory(TASK, HAND), sys.executable, workers, run_seed=0)
    try:
        return evaluate(env, constant_policy(home_action(env.spec.action)), eval_scenes(TASK)[:scenes])
    finally:
        env.close()


def test_three_episodes_on_upstreams_scenes_run_to_the_horizon_with_a_complete_record() -> None:
    result = floor_result(scenes=3, workers=2)
    assert [e.scene.scene_seed for e in result.episodes] == [FIRST_TEST_SEED + i for i in range(3)]
    assert [e.scene.policy_seed for e in result.episodes] == [17, 18, 19]
    assert all(e.steps == 1200 and e.end_cause == EndCause.HORIZON and e.episode_return == 0.0 for e in result.episodes)
    assert all(e.time_to_success_s is None for e in result.episodes)
    assert (result.success_rate, result.standard_error, result.diverged) == (0.0, 0.0, 0)


@pytest.fixture(scope="module")
def floor() -> EvaluationResult:
    return floor_result(scenes=2, workers=2)


def test_the_constant_home_policy_never_succeeds_on_two_scenes(floor: EvaluationResult) -> None:
    assert floor.successes == 0 and len(floor.episodes) == 2


def test_progress_of_the_floor_episodes_is_finite_and_plausible(floor: EvaluationResult) -> None:
    for episode in floor.episodes:
        p = episode.progress
        assert all(map(math.isfinite, (p.min_hand_food_distance, p.max_food_height, p.max_bucket_lift)))
        assert 0.0 < p.min_hand_food_distance < MAX_PLAUSIBLE_DISTANCE
        assert 0.0 < p.max_food_height < MAX_PLAUSIBLE_HEIGHT
        assert not p.food_in_bucket and p.max_bucket_lift < RESTING_LIFT_BOUND
