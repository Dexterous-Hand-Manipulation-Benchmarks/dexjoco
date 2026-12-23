"""The method-side pool with real worker processes running the fake simulation."""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch
from vecenv_contract import AUTORESET_SAME_STEP, check_vec_env

import dexjoco_env.pool as pool_module
from dexjoco_env.eval_protocol import eval_scenes
from dexjoco_env.fake_sim import (
    BUCKET_LIFT,
    DIE_EXIT_CODE,
    FAKE_HORIZON,
    FAKE_LIFT_PER_STEP,
    FAKE_START_DISTANCE,
    SCENE_SEED_ENTRY,
    STEP_ENTRY,
    WRIST_FOOD_DISTANCE,
    FakeFactory,
    fake_spec,
)
from dexjoco_env.messages import Command, StepReply, WorkerJob
from dexjoco_env.pool import DexJocoVecEnv, EndCauses
from dexjoco_env.simulation import PICK_BUCKET

from .helpers import listed

SPEC = fake_spec()
NUM_ENVS = 2
RUN_SEED = 5


def make_pool(
    success_step: int | None = None,
    nan_step: int | None = None,
    hang_step: int | None = None,
    die_step: int | None = None,
    spread: int = 0,
    record_poses: bool = False,
) -> DexJocoVecEnv:
    factory = FakeFactory(SPEC, success_step, nan_step, hang_step, die_step, spread)
    return DexJocoVecEnv(factory, sys.executable, NUM_ENVS, RUN_SEED, record_poses=record_poses)


@pytest.fixture
def pool() -> Iterator[DexJocoVecEnv]:
    env = make_pool(success_step=2)
    try:
        yield env
    finally:
        env.close()


def zero_actions() -> torch.Tensor:
    return torch.zeros(NUM_ENVS, SPEC.action.dim)


def test_the_pool_conforms_to_the_vec_env_contract() -> None:
    env = make_pool(success_step=2, nan_step=3)
    try:
        check_vec_env(env, steps=6)
    finally:
        env.close()


def test_reset_gives_one_float32_observation_per_env(pool: DexJocoVecEnv) -> None:
    obs, info = pool.reset()
    assert obs.shape == (NUM_ENVS, SPEC.observation.dim) and obs.dtype == torch.float32
    assert listed(info["obs_progress"][WRIST_FOOD_DISTANCE]) == [FAKE_START_DISTANCE] * NUM_ENVS
    assert obs[0, SCENE_SEED_ENTRY] != obs[1, SCENE_SEED_ENTRY]
    assert pool.metadata["autoreset_mode"] == AUTORESET_SAME_STEP
    with pytest.raises(RuntimeError, match="record_poses"):  # off by default
        _ = pool.poses


def recorded(env: DexJocoVecEnv) -> list[list[float]]:
    """The fake's pose of every env: [scene seed, episode step]."""
    assert all(pose.dtype == np.float32 for pose in env.poses)
    return [[float(value) for value in pose] for pose in env.poses]


def test_poses_are_those_of_the_ended_episode_on_its_last_step_and_the_reset_pose_after_a_reset() -> None:
    with make_pool(success_step=2, record_poses=True) as env:
        first = listed(env.reset()[0][:, SCENE_SEED_ENTRY])
        assert recorded(env) == [[scene, 0.0] for scene in first]
        env.step(zero_actions())
        assert recorded(env) == [[scene, 1.0] for scene in first]
        obs, _, terminated, _, _ = env.step(zero_actions())
        second = listed(obs[:, SCENE_SEED_ENTRY])
        assert terminated.all() and first != second
        assert recorded(env) == [[scene, 2.0] for scene in first], "the pose was taken after the autoreset"
        env.step(zero_actions())
        assert recorded(env) == [[scene, 1.0] for scene in second]
        scene_seed = eval_scenes(PICK_BUCKET)[7].scene_seed
        env.reset_env(1, scene_seed)
        assert recorded(env) == [[second[0], 1.0], [scene_seed, 0.0]]


def flat(info: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The tensors of a step's info by path."""
    tensors: dict[str, torch.Tensor] = {}
    for key, value in info.items():
        if isinstance(value, EndCauses):
            tensors |= {f"{key}/success": value.success, f"{key}/horizon": value.horizon, f"{key}/nan": value.nan}
        elif isinstance(value, dict):
            tensors |= {f"{key}/{name}": tensor for name, tensor in flat(value).items()}  # pyright: ignore[reportUnknownArgumentType]
        else:
            tensors[key] = value
    return tensors


def test_recording_poses_changes_no_observation_reward_flag_or_info() -> None:
    """Episodes of 2 to 4 steps with a success, or a NaN at step 4, so that both ends occur next to running episodes."""

    def trajectory(record_poses: bool) -> list[dict[str, torch.Tensor]]:
        generator = torch.Generator().manual_seed(0)
        with make_pool(success_step=2, nan_step=4, spread=2, record_poses=record_poses) as env:
            obs, info = env.reset()
            steps = [{"obs": obs, **flat(info)}]
            for _ in range(12):
                actions = 2.0 * torch.rand(NUM_ENVS, SPEC.action.dim, generator=generator) - 1.0
                obs, reward, terminated, truncated, info = env.step(actions)
                flags = {"reward": reward, "terminated": terminated, "truncated": truncated}
                steps.append({"obs": obs, **flags, **flat(info)})
        return steps

    recording, plain = trajectory(True), trajectory(False)
    assert any(step["end_cause/nan"].any() for step in plain[1:])
    assert any(step["end_cause/success"].any() for step in plain[1:])
    for with_poses, without in zip(recording, plain, strict=True):
        assert with_poses.keys() == without.keys()
        for name, values in without.items():
            assert with_poses[name].dtype == values.dtype
            same = torch.allclose(with_poses[name].double(), values.double(), rtol=0.0, atol=0.0, equal_nan=True)
            assert same, name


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


def test_log_values_are_nan_where_no_episode_ended_and_their_mean_is_over_the_ended_rows() -> None:
    num_envs, spread = 4, 1
    env = DexJocoVecEnv(FakeFactory(SPEC, success_step=2, success_step_spread=spread), sys.executable, num_envs, 7)
    staggered_steps = 0
    try:
        env.reset()
        for _ in range(2 + spread):
            _, _, _, _, info = env.step(torch.zeros(num_envs, SPEC.action.dim))
            ended = info["_final_obs"]
            staggered_steps += int(bool(ended.any()) and not bool(ended.all()))
            for key in ("nan", "success", "episode_length"):
                assert torch.equal(torch.isnan(info["log"][key]), ~ended)
            if ended.any():
                assert torch.nanmean(info["log"]["success"]) == info["log"]["success"][ended].mean() == 1.0
                assert torch.nanmean(info["log"]["nan"]) == 0.0
    finally:
        env.close()
    assert staggered_steps >= 1  # else the test would not tell the mean over all rows from the mean over ended rows


@pytest.mark.parametrize("worker_id", [-1, NUM_ENVS])
def test_reset_env_refuses_a_worker_that_does_not_exist(pool: DexJocoVecEnv, worker_id: int) -> None:
    with pytest.raises(ValueError, match="outside 0..1"):
        pool.reset_env(worker_id, scene_seed=1)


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
    env = make_pool(nan_step=1, record_poses=True)
    try:
        scenes = listed(env.reset()[0][:, SCENE_SEED_ENTRY])
        _, reward, terminated, _, info = env.step(zero_actions())
        assert terminated.all() and listed(reward) == [0.0, 0.0]
        assert listed(info["log"]["nan"]) == [1.0, 1.0] and info["end_cause"].nan.all()
        assert recorded(env) == [[scene, 0.0] for scene in scenes], "a NaN end keeps the last finite pose"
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


@pytest.mark.parametrize("dead_before_its_job_is_sent", [False, True])
def test_a_worker_that_dies_is_reported_loudly(
    monkeypatch: pytest.MonkeyPatch, dead_before_its_job_is_sent: bool
) -> None:
    if dead_before_its_job_is_sent:

        class ExitedPopen(subprocess.Popen[bytes]):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self.wait()

        monkeypatch.setattr(subprocess, "Popen", ExitedPopen)
    with pytest.raises(RuntimeError, match="exited with code"):
        DexJocoVecEnv(FakeFactory(SPEC), "/usr/bin/false", 1, RUN_SEED)


def test_reset_env_starts_one_env_in_the_given_scene(pool: DexJocoVecEnv) -> None:
    first, _ = pool.reset()
    scene_seed = eval_scenes(PICK_BUCKET)[7].scene_seed
    observation = pool.reset_env(1, scene_seed)
    assert observation[SCENE_SEED_ENTRY] == scene_seed and observation[STEP_ENTRY] == 0
    obs, _, _, _, _ = pool.step(zero_actions())
    assert obs[1, SCENE_SEED_ENTRY] == scene_seed and obs[0, SCENE_SEED_ENTRY] == first[0, SCENE_SEED_ENTRY]


SHORT_CLOSE_TIMEOUT_S = 1.0


def stopped_workers(env: DexJocoVecEnv) -> list[subprocess.Popen[bytes]]:
    """Freeze every worker, as a hung simulation does: it neither reads CLOSE nor exits."""
    processes = list(env._processes)  # pyright: ignore[reportPrivateUsage]
    for process in processes:
        os.kill(process.pid, signal.SIGSTOP)
    return processes


def test_close_kills_a_hung_worker_and_reaps_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pool_module, "CLOSE_TIMEOUT_S", SHORT_CLOSE_TIMEOUT_S)
    env = make_pool()
    processes = stopped_workers(env)
    env.close()
    assert all(process.returncode is not None for process in processes)


def test_close_waits_for_all_workers_under_one_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pool_module, "CLOSE_TIMEOUT_S", SHORT_CLOSE_TIMEOUT_S)
    env = make_pool()
    stopped_workers(env)
    started = time.monotonic()
    env.close()
    assert time.monotonic() - started < 1.8 * SHORT_CLOSE_TIMEOUT_S  # one wait per worker would take NUM_ENVS times


def test_close_twice_is_harmless() -> None:
    env = make_pool()
    env.close()
    env.close()


def test_a_pool_is_a_context_manager_that_closes_on_exit() -> None:
    with make_pool() as env:
        processes = list(env._processes)  # pyright: ignore[reportPrivateUsage]
        env.reset()
    assert all(process.returncode is not None for process in processes)


def test_a_failed_construction_stops_the_workers_already_started(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[subprocess.Popen[bytes]] = []
    start_worker = DexJocoVecEnv._start_worker  # pyright: ignore[reportPrivateUsage]

    def second_start_fails(self: DexJocoVecEnv, python: str, job: WorkerJob) -> None:
        if started:
            raise OSError("cannot start the second worker")
        start_worker(self, python, job)
        started.append(self._processes[-1])  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(DexJocoVecEnv, "_start_worker", second_start_fails)
    with pytest.raises(OSError, match="second worker"):
        make_pool()
    assert started[0].returncode is not None


def test_a_worker_that_dies_mid_step_is_reported_with_its_exit_code_and_the_pool_is_then_closed() -> None:
    env = make_pool(die_step=2)
    env.reset()
    env.step(zero_actions())
    with pytest.raises(RuntimeError, match=f"exited with code {DIE_EXIT_CODE}"):
        env.step(zero_actions())
    with pytest.raises(RuntimeError, match="pool is closed"):
        env.step(zero_actions())  # no reply of the failed step is left to be read as this step's


def test_a_hung_worker_ends_in_a_timeout_and_the_pool_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pool_module, "REPLY_TIMEOUT_S", SHORT_CLOSE_TIMEOUT_S)
    monkeypatch.setattr(pool_module, "CLOSE_TIMEOUT_S", SHORT_CLOSE_TIMEOUT_S)
    env = make_pool(hang_step=1)
    processes = list(env._processes)  # pyright: ignore[reportPrivateUsage]
    env.reset()
    with pytest.raises(TimeoutError, match="hung"):
        env.step(zero_actions())
    assert all(process.returncode is not None for process in processes)
    with pytest.raises(RuntimeError, match="pool is closed"):
        env.reset()


def test_sending_to_a_dead_worker_gives_the_same_error_as_reading_from_one() -> None:
    with make_pool() as env:
        env.reset()
        process = env._processes[0]  # pyright: ignore[reportPrivateUsage]
        process.kill()
        process.wait()
        with pytest.raises(RuntimeError, match="exited with code"):
            env.step(zero_actions())


def test_stepping_before_the_first_reset_is_refused_by_the_pool(pool: DexJocoVecEnv) -> None:
    with pytest.raises(RuntimeError, match="reset"):
        pool.step(zero_actions())
    pool.reset()
    pool.step(zero_actions())  # the workers are still alive


def test_a_reply_of_the_wrong_type_is_an_error_naming_both_types(pool: DexJocoVecEnv) -> None:
    pool.reset()
    pool._send(0, Command.RESET, b"")  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(RuntimeError, match="ResetReply.*StepReply"):
        pool._receive(0, StepReply)  # pyright: ignore[reportPrivateUsage]


def test_obs_progress_equals_step_progress_while_the_episode_goes_on(pool: DexJocoVecEnv) -> None:
    pool.reset()
    _, _, _, _, info = pool.step(zero_actions())
    assert not info["_final_obs"].any()
    assert all(torch.equal(info["obs_progress"][k], v) for k, v in info["step_progress"].items())


def test_step_progress_is_this_steps_sample_of_every_env_also_on_the_ending_step(pool: DexJocoVecEnv) -> None:
    pool.reset()
    for step in (1, 2):  # the fixture's episodes succeed at step 2
        _, _, _, _, info = pool.step(zero_actions())
        assert listed(info["step_progress"][WRIST_FOOD_DISTANCE]) == [FAKE_START_DISTANCE - step] * NUM_ENVS
        assert listed(info["step_progress"][BUCKET_LIFT]) == pytest.approx([FAKE_LIFT_PER_STEP * step] * NUM_ENVS)
    assert info["_final_obs"].all()
    assert listed(info["obs_progress"][WRIST_FOOD_DISTANCE]) == [FAKE_START_DISTANCE] * NUM_ENVS  # the reset state


def test_step_progress_is_nan_where_the_simulation_diverged_and_obs_progress_is_the_reset_state() -> None:
    env = make_pool(nan_step=1)
    try:
        env.reset()
        _, _, _, _, info = env.step(zero_actions())
        assert all(torch.isnan(values).all() for values in info["step_progress"].values())
        assert listed(info["obs_progress"][WRIST_FOOD_DISTANCE]) == [FAKE_START_DISTANCE] * NUM_ENVS
    finally:
        env.close()
