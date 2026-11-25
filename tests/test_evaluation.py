"""The evaluation loop on the fake simulation: scenes, aggregation, independence from the number of envs."""

import sys
from collections.abc import Iterator

import pytest
import torch

from dexjoco_bench.eval_protocol import EvalScene, eval_scenes, load_protocol
from dexjoco_bench.evaluation import EpisodeResult, EvaluationResult, evaluate, uniform_random_policy
from dexjoco_bench.fake_sim import (
    FAKE_RISE_PER_STEP,
    FOOD_IN_BUCKET,
    FOOD_IN_BUCKET_STEP,
    FOOD_RISE,
    SCENE_SEED_ENTRY,
    FakeFactory,
)
from dexjoco_bench.messages import EndCause
from dexjoco_bench.pool import DexJocoVecEnv
from dexjoco_bench.simulation import PICK_BUCKET

from .helpers import FAKE_HORIZON, fake_spec

SPEC = fake_spec()
SCENES = eval_scenes(PICK_BUCKET)[:5]
SUCCESS_STEP = FOOD_IN_BUCKET_STEP  # so that a successful episode also has the food in the bucket
SPREAD = 2  # staggered runs succeed at SUCCESS_STEP + scene seed % (SPREAD + 1)


def zero_policy(observations: torch.Tensor) -> torch.Tensor:
    return torch.zeros(len(observations), SPEC.action.dim)


def run(
    num_envs: int, success_step: int | None = SUCCESS_STEP, nan_step: int | None = None, spread: int = 0
) -> EvaluationResult:
    factory = FakeFactory(SPEC, success_step, nan_step, success_step_spread=spread)
    env = DexJocoVecEnv(factory, sys.executable, num_envs, run_seed=1)
    try:
        return evaluate(env, zero_policy, SCENES)
    finally:
        env.close()


@pytest.fixture(scope="module")
def two_envs() -> Iterator[EvaluationResult]:
    yield run(num_envs=2)


def test_every_scene_is_played_once_in_order_and_the_seeds_are_upstreams(two_envs: EvaluationResult) -> None:
    assert tuple(e.scene for e in two_envs.episodes) == SCENES
    protocol = load_protocol()
    assert [e.scene.scene_seed for e in two_envs.episodes] == list(protocol.test_scene_seeds[PICK_BUCKET][:5])
    assert [e.scene.policy_seed for e in two_envs.episodes] == list(protocol.policy_seeds[PICK_BUCKET][:5])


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
    assert episode.progress[FOOD_IN_BUCKET] == 1.0  # the fake puts the food in the bucket at step 3
    assert two_envs.successes == len(SCENES)
    assert two_envs.mean_time_to_success_s == pytest.approx(SUCCESS_STEP * SPEC.control_dt)


def test_the_result_does_not_depend_on_the_number_of_envs(two_envs: EvaluationResult) -> None:
    assert run(num_envs=1) == two_envs
    assert run(num_envs=3) == two_envs  # 5 scenes on 3 envs: the second round leaves one env idle


def test_more_envs_than_scenes_leave_the_extra_envs_idle_and_change_nothing(two_envs: EvaluationResult) -> None:
    assert run(num_envs=len(SCENES) + 2) == two_envs


def test_envs_that_finish_at_different_steps_give_every_scene_its_own_result() -> None:
    results = [run(num_envs=n, spread=SPREAD) for n in (1, 2, 3, len(SCENES) + 2)]
    assert all(result == results[0] for result in results)
    for episode in results[0].episodes:  # the episode of each scene ends where that scene's seed says
        expected_steps = SUCCESS_STEP + episode.scene.scene_seed % (SPREAD + 1)
        assert (episode.steps, episode.end_cause) == (expected_steps, EndCause.SUCCESS)
    assert len({e.steps for e in results[0].episodes}) == SPREAD + 1  # all lengths occur in these scenes


def test_an_episode_without_success_runs_to_the_horizon_and_has_no_time_to_success() -> None:
    result = run(num_envs=2, success_step=None)
    assert all(e.end_cause == EndCause.HORIZON and e.steps == FAKE_HORIZON and not e.success for e in result.episodes)
    assert result.success_rate == 0.0 and result.mean_time_to_success_s is None
    assert all(e.episode_return == 0.0 and e.time_to_success_s is None for e in result.episodes)


def test_a_diverged_episode_is_a_failure_and_is_counted() -> None:
    result = run(num_envs=2, success_step=None, nan_step=2)
    assert result.diverged == len(SCENES) and result.successes == 0
    assert result.episodes[0].progress[FOOD_RISE] == pytest.approx(FAKE_RISE_PER_STEP)  # step 1 only


def test_the_uniform_random_policy_is_in_range_varies_and_follows_its_seed() -> None:
    first, again, other = (uniform_random_policy(SPEC.action.dim, seed) for seed in (3, 3, 4))
    observations = torch.zeros(6, 2)
    actions = first(observations)
    assert actions.shape == (6, SPEC.action.dim) and bool((actions.abs() <= 1.0).all())
    assert len({float(a) for a in actions[:, 0]}) == 6
    assert torch.equal(actions, again(observations)) and not torch.equal(actions, other(observations))


def test_a_random_policy_run_with_the_fake_is_complete_and_repeatable() -> None:
    def random_run() -> EvaluationResult:
        env = DexJocoVecEnv(FakeFactory(SPEC, SUCCESS_STEP), sys.executable, 2, run_seed=1)
        try:
            return evaluate(env, uniform_random_policy(SPEC.action.dim, seed=17), SCENES)
        finally:
            env.close()

    result = random_run()
    assert len(result.episodes) == len(SCENES) and result == random_run()


def result_with(successes: int, episodes: int) -> EvaluationResult:
    progress = {FOOD_RISE: 1.0}
    scene = EvalScene(0, 0)
    outcomes = [i < successes for i in range(episodes)]
    return EvaluationResult(
        "t", "h", tuple(EpisodeResult(scene, ok, 1, None, 0.0, EndCause.NONE, progress) for ok in outcomes)
    )


def test_the_wilson_interval_of_three_successes_in_four_episodes() -> None:
    result = result_with(3, 4)
    assert result.success_rate == 0.75
    low, high = result.success_interval
    assert (low, high) == pytest.approx((0.3006, 0.9544), abs=1e-3)


def test_the_wilson_interval_is_not_empty_at_zero_successes() -> None:
    low, high = result_with(0, 150).success_interval
    assert low == pytest.approx(0.0, abs=1e-12) and high == pytest.approx(0.0249, abs=1e-3)  # 0/150: up to 2.5 %
    assert result_with(0, 10).success_interval[1] == pytest.approx(0.2775, abs=1e-3)


def test_no_scenes_is_an_error() -> None:
    env = DexJocoVecEnv(FakeFactory(SPEC), sys.executable, 1, run_seed=1)
    try:
        with pytest.raises(ValueError, match="No scenes"):
            evaluate(env, zero_policy, [])
    finally:
        env.close()
