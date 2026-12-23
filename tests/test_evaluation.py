"""The evaluation loop on the fake simulation: scenes, aggregation, independence from the number of envs."""

import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import asdict

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from dexjoco_env.eval_protocol import EvalScene, eval_scenes, load_protocol
from dexjoco_env.evaluation import (
    EpisodeResult,
    EvaluationResult,
    evaluate,
    evaluate_with_poses,
    uniform_random_policy,
)
from dexjoco_env.fake_sim import (
    FAKE_HORIZON,
    FAKE_RISE_PER_STEP,
    FOOD_IN_BUCKET,
    FOOD_IN_BUCKET_STEP,
    FOOD_RISE,
    SCENE_SEED_ENTRY,
    FakeFactory,
    fake_spec,
)
from dexjoco_env.messages import EndCause
from dexjoco_env.pool import DexJocoVecEnv
from dexjoco_env.simulation import PICK_BUCKET

from .helpers import listed

SPEC = fake_spec()
SCENES = eval_scenes(PICK_BUCKET)[:5]
SUCCESS_STEP = FOOD_IN_BUCKET_STEP  # so that a successful episode also has the food in the bucket
SPREAD = 2  # staggered runs succeed at SUCCESS_STEP + scene seed % (SPREAD + 1)


def zero_policy(observations: torch.Tensor, scenes: Sequence[EvalScene]) -> torch.Tensor:
    return torch.zeros(len(observations), SPEC.action.dim)


def run(
    num_envs: int,
    success_step: int | None = SUCCESS_STEP,
    nan_step: int | None = None,
    spread: int = 0,
    record_poses: bool = False,
) -> EvaluationResult:
    factory = FakeFactory(SPEC, success_step, nan_step, success_step_spread=spread)
    env = DexJocoVecEnv(factory, sys.executable, num_envs, run_seed=1, record_poses=record_poses)
    try:
        return evaluate(env, zero_policy, SCENES)
    finally:
        env.close()


def run_with_poses(
    num_envs: int, success_step: int | None = SUCCESS_STEP, nan_step: int | None = None, spread: int = 0
) -> EvaluationResult:
    """The result of `evaluate_with_poses`, after checking that it has a pose per state of every episode.

    The fake's pose is [scene seed, episode step], so each row says which state it shows.
    """
    factory = FakeFactory(SPEC, success_step, nan_step, success_step_spread=spread)
    with DexJocoVecEnv(factory, sys.executable, num_envs, run_seed=1, record_poses=True) as env:
        result, trajectories = evaluate_with_poses(env, zero_policy, SCENES)
    recorded: tuple[NDArray[np.float32], ...] = trajectories
    assert isinstance(recorded, tuple) and len(recorded) == len(result.episodes)
    for episode, poses in zip(result.episodes, recorded, strict=True):
        assert poses.dtype == np.float32
        assert poses.tolist() == [[episode.scene.scene_seed, step] for step in range(episode.steps + 1)]
    return result


@pytest.fixture(scope="module")
def two_envs() -> Iterator[EvaluationResult]:
    yield run(num_envs=2)


def test_every_scene_is_played_once_in_order_and_the_seeds_are_upstreams(two_envs: EvaluationResult) -> None:
    assert tuple(e.scene for e in two_envs.episodes) == SCENES
    protocol = load_protocol()
    assert [e.scene.scene_seed for e in two_envs.episodes] == list(protocol.test_scene_seeds[PICK_BUCKET][:5])
    assert [e.scene.policy_seed for e in two_envs.episodes] == list(protocol.policy_seeds[PICK_BUCKET][:5])
    # Adapters write the whole result to json, also during training: it holds no poses.
    assert set(asdict(two_envs)) == {"task", "hand", "episodes"}
    json.dumps(asdict(two_envs))


def test_the_policy_sees_each_scene_it_is_asked_to_play() -> None:
    seen: set[int] = set()

    def recording_policy(observations: torch.Tensor, scenes: Sequence[EvalScene]) -> torch.Tensor:
        seen.update(int(seed) for seed in observations[:, SCENE_SEED_ENTRY])
        return zero_policy(observations, scenes)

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
    results = [run_with_poses(num_envs=n, spread=SPREAD) for n in (1, 2, 3, len(SCENES) + 2)]
    assert all(result == results[0] for result in results)
    assert run(num_envs=2, spread=SPREAD) == results[0]  # recording changes no result
    assert run(num_envs=2, spread=SPREAD, record_poses=True) == results[0]
    for episode in results[0].episodes:  # the episode of each scene ends where that scene's seed says
        expected_steps = SUCCESS_STEP + episode.scene.scene_seed % (SPREAD + 1)
        assert (episode.steps, episode.end_cause) == (expected_steps, EndCause.SUCCESS)
    assert len({e.steps for e in results[0].episodes}) == SPREAD + 1  # all lengths occur in these scenes


def test_an_episode_without_success_runs_to_the_horizon_and_has_no_time_to_success() -> None:
    result = run_with_poses(num_envs=2, success_step=None)
    assert all(e.end_cause == EndCause.HORIZON and e.steps == FAKE_HORIZON and not e.success for e in result.episodes)
    assert result.success_rate == 0.0 and result.mean_time_to_success_s is None
    assert all(e.episode_return == 0.0 and e.time_to_success_s is None for e in result.episodes)


def test_a_diverged_episode_is_a_failure_and_is_counted() -> None:
    result = run_with_poses(num_envs=2, success_step=None, nan_step=2)
    assert [e.steps for e in result.episodes] == [1] * len(SCENES)  # the finite ones
    assert result.diverged == len(SCENES) and result.successes == 0
    assert result.episodes[0].progress[FOOD_RISE] == pytest.approx(FAKE_RISE_PER_STEP)  # step 1 only


def test_the_uniform_random_policy_is_in_range_varies_and_follows_the_policy_seed_of_each_scene() -> None:
    scenes = [EvalScene(10, 3), EvalScene(11, 3), EvalScene(12, 4)]
    observations = torch.zeros(len(scenes), 2)
    actions = uniform_random_policy(SPEC.action.dim)(observations, scenes)
    again = uniform_random_policy(SPEC.action.dim)(observations, scenes)
    assert actions.shape == (3, SPEC.action.dim) and bool((actions.abs() <= 1.0).all())
    assert torch.equal(actions, again)
    assert torch.equal(actions[0], actions[1])  # same policy seed, first call: same draw
    assert not torch.equal(actions[0], actions[2])


def test_the_uniform_random_policy_continues_the_stream_of_a_scene_whichever_rows_ask() -> None:
    scene, other = EvalScene(10, 3), EvalScene(11, 4)
    observations = torch.zeros(1, 2)
    alone = uniform_random_policy(SPEC.action.dim)
    first, second = alone(observations, [scene]), alone(observations, [scene])
    mixed = uniform_random_policy(SPEC.action.dim)
    both = mixed(torch.zeros(2, 2), [other, scene])
    assert torch.equal(both[1], first[0])
    assert torch.equal(mixed(observations, [scene])[0], second[0]) and not torch.equal(first, second)


def test_a_random_policy_plays_the_same_actions_in_every_scene_whatever_the_number_of_envs() -> None:
    def actions_by_scene(num_envs: int) -> dict[int, list[list[float]]]:
        recorded: dict[int, list[list[float]]] = {}
        random = uniform_random_policy(SPEC.action.dim)

        def recording_policy(observations: torch.Tensor, scenes: Sequence[EvalScene]) -> torch.Tensor:
            actions = random(observations, scenes)
            for scene, action in zip(scenes, actions, strict=True):
                recorded.setdefault(scene.scene_seed, []).append(listed(action))
            return actions

        env = DexJocoVecEnv(FakeFactory(SPEC, SUCCESS_STEP), sys.executable, num_envs, run_seed=1)
        try:
            evaluate(env, recording_policy, SCENES)
        finally:
            env.close()
        return recorded

    one, three = actions_by_scene(1), actions_by_scene(3)
    assert set(one) == {scene.scene_seed for scene in SCENES}
    assert one == three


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


def test_poses_of_a_pool_that_does_not_record_are_an_error_before_the_first_episode() -> None:
    with DexJocoVecEnv(FakeFactory(SPEC), sys.executable, 1, run_seed=1) as env:
        with pytest.raises(ValueError, match="record_poses"):
            evaluate_with_poses(env, zero_policy, SCENES)
        assert env.total_env_steps == 0


def test_no_scenes_is_an_error() -> None:
    env = DexJocoVecEnv(FakeFactory(SPEC), sys.executable, 1, run_seed=1)
    try:
        with pytest.raises(ValueError, match="No scenes"):
            evaluate(env, zero_policy, [])
    finally:
        env.close()
