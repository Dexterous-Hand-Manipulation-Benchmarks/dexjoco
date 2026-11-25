"""The method-side pool with real worker processes running the fake simulation."""

import sys
from collections.abc import Iterator

import pytest
import torch

from dexjoco_bench.fake_sim import SCENE_SEED_ENTRY, STEP_ENTRY, FakeFactory
from dexjoco_bench.pool import AUTORESET_SAME_STEP, DexJocoVecEnv

from .helpers import FAKE_HORIZON, fake_spec, listed

SPEC = fake_spec()
NUM_ENVS = 2
RUN_SEED = 5


def make_pool(success_step: int | None = None, nan_step: int | None = None) -> DexJocoVecEnv:
    return DexJocoVecEnv(FakeFactory(SPEC, success_step, nan_step), sys.executable, NUM_ENVS, RUN_SEED)


@pytest.fixture
def pool() -> Iterator[DexJocoVecEnv]:
    env = make_pool(success_step=2)
    try:
        yield env
    finally:
        env.close()


def zero_actions() -> torch.Tensor:
    return torch.zeros(NUM_ENVS, SPEC.action.dim)


def test_reset_gives_one_float32_observation_per_env(pool: DexJocoVecEnv) -> None:
    obs, info = pool.reset()
    assert obs.shape == (NUM_ENVS, SPEC.observation.dim) and obs.dtype == torch.float32 and info == {}
    assert obs[0, SCENE_SEED_ENTRY] != obs[1, SCENE_SEED_ENTRY]
    assert pool.metadata["autoreset_mode"] == AUTORESET_SAME_STEP


def test_success_step_is_terminal_with_reward_final_obs_and_autoreset(pool: DexJocoVecEnv) -> None:
    first_obs, _ = pool.reset()
    pool.step(zero_actions())
    obs, reward, terminated, truncated, info = pool.step(zero_actions())
    assert listed(reward) == [1.0, 1.0] and listed(terminated) == [True, True] and listed(truncated) == [False] * 2
    assert listed(info["_final_obs"]) == [True, True]
    assert listed(info["final_obs"][:, STEP_ENTRY]) == [2.0, 2.0]
    assert listed(obs[:, STEP_ENTRY]) == [0.0, 0.0]
    assert not torch.equal(obs[:, SCENE_SEED_ENTRY], first_obs[:, SCENE_SEED_ENTRY])
    assert listed(info["log"]["success"]) == [1.0, 1.0] and listed(info["log"]["episode_length"]) == [2.0, 2.0]
    assert info["end_cause"].success.all() and not info["end_cause"].nan.any()


def test_horizon_is_truncated_not_terminated() -> None:
    env = make_pool()
    try:
        env.reset()
        for _ in range(FAKE_HORIZON - 1):
            env.step(zero_actions())
        _, _, terminated, truncated, info = env.step(zero_actions())
        assert listed(terminated) == [False] * 2 and listed(truncated) == [True] * 2
        assert info["end_cause"].horizon.all()
    finally:
        env.close()


def test_nan_state_is_terminal_and_the_pool_keeps_running() -> None:
    env = make_pool(nan_step=1)
    try:
        env.reset()
        _, reward, terminated, _, info = env.step(zero_actions())
        assert terminated.all() and listed(reward) == [0.0, 0.0]
        assert listed(info["log"]["nan"]) == [1.0, 1.0] and info["end_cause"].nan.all()
        env.step(zero_actions())
    finally:
        env.close()


def test_steps_without_an_end_report_no_final_obs(pool: DexJocoVecEnv) -> None:
    pool.reset()
    obs, _, terminated, truncated, info = pool.step(zero_actions())
    assert not info["_final_obs"].any() and not terminated.any() and not truncated.any()
    assert torch.equal(info["final_obs"], obs)


def test_non_finite_actions_are_refused_with_the_likely_cause(pool: DexJocoVecEnv) -> None:
    pool.reset()
    bad = zero_actions()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        pool.step(bad)


def test_reset_takes_no_seed(pool: DexJocoVecEnv) -> None:
    with pytest.raises(ValueError, match="run seed"):
        pool.reset(seed=1)


def test_a_worker_that_dies_is_reported_loudly() -> None:
    with pytest.raises(RuntimeError, match="exited with code"):
        DexJocoVecEnv(FakeFactory(SPEC), "/usr/bin/false", 1, RUN_SEED)


def test_reset_env_starts_one_env_in_the_given_scene(pool: DexJocoVecEnv) -> None:
    first, _ = pool.reset()
    scene_seed = 10_004_007
    observation = pool.reset_env(1, scene_seed)
    assert observation[SCENE_SEED_ENTRY] == scene_seed and observation[STEP_ENTRY] == 0
    obs, _, _, _, _ = pool.step(zero_actions())
    assert obs[1, SCENE_SEED_ENTRY] == scene_seed and obs[0, SCENE_SEED_ENTRY] == first[0, SCENE_SEED_ENTRY]
