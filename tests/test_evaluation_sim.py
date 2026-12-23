"""Evaluation and the floor policy on the real simulation (pick bucket, Inspire)."""

import math
import sys

import numpy as np
import pytest
from numpy.typing import NDArray

from dexjoco_env.action_map import home_action
from dexjoco_env.eval_protocol import eval_scenes
from dexjoco_env.evaluation import EvaluationResult, constant_policy, evaluate_with_poses
from dexjoco_env.messages import EndCause
from dexjoco_env.pool import DexJocoVecEnv
from dexjoco_env.simulation import INSPIRE, PICK_BUCKET, UpstreamFactory
from dexjoco_env.spec import TaskSpec

pytestmark = pytest.mark.sim

TASK, HAND = PICK_BUCKET, INSPIRE
MAX_PLAUSIBLE_DISTANCE = 2.0  # metres; the whole workspace is well inside
RESTING_RISE_BOUND = 0.005  # metres; a food that nobody touches stays on the table
RESTING_LIFT_BOUND = 0.01  # metres; a hand that does not move lifts nothing


def floor_result(scenes: int, workers: int) -> tuple[EvaluationResult, tuple[NDArray[np.float32], ...], TaskSpec]:
    env = DexJocoVecEnv(UpstreamFactory(TASK, HAND), sys.executable, workers, run_seed=0, record_poses=True)
    try:
        policy = constant_policy(home_action(env.spec.action))
        result, trajectories = evaluate_with_poses(env, policy, eval_scenes(TASK)[:scenes])
        return result, trajectories, env.spec
    finally:
        env.close()


def test_three_episodes_on_upstreams_scenes_run_to_the_horizon_with_a_complete_record() -> None:
    result, trajectories, spec = floor_result(scenes=3, workers=2)
    assert tuple(e.scene for e in result.episodes) == eval_scenes(TASK)[:3]
    assert all(
        e.steps == spec.horizon and e.end_cause == EndCause.HORIZON and e.episode_return == 0.0 for e in result.episodes
    )
    assert all(e.time_to_success_s is None for e in result.episodes)
    assert (result.success_rate, result.diverged) == (0.0, 0)
    assert len(trajectories) == 3
    assert all(len(poses) == spec.horizon + 1 and np.isfinite(poses).all() for poses in trajectories)
    assert not np.array_equal(trajectories[0][0], trajectories[2][0])  # the scenes one worker played one after another


@pytest.fixture(scope="module")
def floor() -> EvaluationResult:
    return floor_result(scenes=2, workers=2)[0]


def test_the_constant_home_policy_never_succeeds_on_two_scenes(floor: EvaluationResult) -> None:
    assert floor.successes == 0 and len(floor.episodes) == 2


def test_progress_of_the_floor_episodes_is_finite_and_plausible(floor: EvaluationResult) -> None:
    for episode in floor.episodes:
        p = episode.progress
        assert all(map(math.isfinite, p.values()))
        assert 0.0 < p["min_wrist_food_distance"] < MAX_PLAUSIBLE_DISTANCE
        assert abs(p["max_food_rise"]) < RESTING_RISE_BOUND and p["hand_food_contact"] == 0.0
        assert p["food_in_bucket"] == 0.0 and p["max_bucket_lift"] < RESTING_LIFT_BOUND
