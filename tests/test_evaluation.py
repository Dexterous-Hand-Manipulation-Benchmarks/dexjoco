"""The evaluation loop on the fake simulation: scenes, aggregation, independence from the number of envs."""

import math
import sys
from collections.abc import Iterator

import pytest
import torch

from dexjoco_bench.eval_protocol import EvalScene, eval_scenes
from dexjoco_bench.evaluation import EpisodeResult, EvaluationResult, evaluate
from dexjoco_bench.fake_sim import FOOD_IN_BUCKET_STEP, SCENE_SEED_ENTRY, FakeFactory
from dexjoco_bench.messages import EndCause
from dexjoco_bench.pool import DexJocoVecEnv
from dexjoco_bench.progress import EpisodeProgress

from .helpers import FAKE_HORIZON, fake_spec

SPEC = fake_spec()
SCENES = eval_scenes("pick_bucket")[:5]
SUCCESS_STEP = FOOD_IN_BUCKET_STEP  # so that a successful episode also has the food in the bucket


def zero_policy(observations: torch.Tensor) -> torch.Tensor:
    return torch.zeros(len(observations), SPEC.action.dim)


def run(num_envs: int, success_step: int | None = SUCCESS_STEP, nan_step: int | None = None) -> EvaluationResult:
    env = DexJocoVecEnv(FakeFactory(SPEC, success_step, nan_step), sys.executable, num_envs, run_seed=1)
    try:
        return evaluate(env, zero_policy, SCENES)
    finally:
        env.close()


@pytest.fixture(scope="module")
def two_envs() -> Iterator[EvaluationResult]:
    yield run(num_envs=2)


def test_every_scene_is_played_once_in_order_and_the_seeds_are_upstreams(two_envs: EvaluationResult) -> None:
    assert tuple(e.scene for e in two_envs.episodes) == SCENES
    assert [e.scene.scene_seed for e in two_envs.episodes] == [10_004_000 + i for i in range(5)]
    assert [e.scene.policy_seed for e in two_envs.episodes] == [17 + i for i in range(5)]


def test_the_policy_sees_each_scene_it_is_asked_to_play() -> None:
    seen: set[int] = set()

    def recording_policy(observations: torch.Tensor) -> torch.Tensor:
        seen.update(int(seed) for seed in observations[:, SCENE_SEED_ENTRY])
        return zero_policy(observations)

    env = DexJocoVecEnv(FakeFactory(SPEC, SUCCESS_STEP), sys.executable, 2, run_seed=1)
    try:
        evaluate(env, recording_policy, SCENES)
    finally:
        env.close()
    assert {s.scene_seed for s in SCENES} <= seen
    assert not any(SPEC.seeds.train_start <= seed < SPEC.seeds.train_start + SPEC.seeds.train_width for seed in seen)


def test_success_records_steps_time_return_and_progress(two_envs: EvaluationResult) -> None:
    episode = two_envs.episodes[0]
    assert (episode.success, episode.steps, episode.end_cause) == (True, SUCCESS_STEP, EndCause.SUCCESS)
    assert episode.time_to_success_s == pytest.approx(SUCCESS_STEP * SPEC.control_dt)
    assert episode.episode_return == 1.0
    assert episode.progress.food_in_bucket  # the fake puts the food in the bucket at step 3
    assert two_envs.successes == len(SCENES) and two_envs.standard_error == 0.0
    assert two_envs.mean_time_to_success_s == pytest.approx(SUCCESS_STEP * SPEC.control_dt)


def test_the_result_does_not_depend_on_the_number_of_envs(two_envs: EvaluationResult) -> None:
    assert run(num_envs=1) == two_envs
    assert run(num_envs=3) == two_envs  # more envs than a round of scenes leaves some envs idle at the end


def test_an_episode_without_success_runs_to_the_horizon_and_has_no_time_to_success() -> None:
    result = run(num_envs=2, success_step=None)
    assert all(e.end_cause == EndCause.HORIZON and e.steps == FAKE_HORIZON and not e.success for e in result.episodes)
    assert result.success_rate == 0.0 and result.mean_time_to_success_s is None
    assert all(e.episode_return == 0.0 and e.time_to_success_s is None for e in result.episodes)


def test_a_diverged_episode_is_a_failure_and_is_counted() -> None:
    result = run(num_envs=2, success_step=None, nan_step=2)
    assert result.diverged == len(SCENES) and result.successes == 0
    assert result.episodes[0].progress.max_food_height == pytest.approx(0.1)  # step 1 only


def test_the_binomial_standard_error() -> None:
    progress = EpisodeProgress(1.0, 1.0, False, 0.0)
    scene = EvalScene(0, 0)
    outcomes = [True, True, True, False]
    result = EvaluationResult(
        "t", "h", tuple(EpisodeResult(scene, ok, 1, None, 0.0, EndCause.NONE, progress) for ok in outcomes)
    )
    assert result.success_rate == 0.75
    assert result.standard_error == pytest.approx(math.sqrt(0.75 * 0.25 / 4))


def test_no_scenes_is_an_error() -> None:
    env = DexJocoVecEnv(FakeFactory(SPEC), sys.executable, 1, run_seed=1)
    try:
        with pytest.raises(ValueError, match="No scenes"):
            evaluate(env, zero_policy, [])
    finally:
        env.close()
