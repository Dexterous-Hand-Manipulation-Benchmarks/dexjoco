"""The worker logic against the fake simulation, in one process."""

import numpy as np
import pytest
from numpy.typing import NDArray

from dexjoco_bench.eval_protocol import eval_scenes
from dexjoco_bench.fake_sim import (
    FIRST_HAND_TARGET_ENTRY,
    FIRST_TCP_DELTA_ENTRY,
    SCENE_SEED_ENTRY,
    STEP_ENTRY,
    FakeFactory,
)
from dexjoco_bench.messages import EndCause, StepReply, from_wire
from dexjoco_bench.reward import StepView, SuccessReward
from dexjoco_bench.simulation import PICK_BUCKET
from dexjoco_bench.worker import Worker

from .helpers import FAKE_HORIZON, fake_spec

SPEC = fake_spec()
ZERO_ACTION = np.zeros(SPEC.action.dim, dtype=np.float32)
RUN_SEED = 11


def worker(success_step: int | None = None, nan_step: int | None = None, worker_id: int = 0) -> Worker:
    created = Worker(FakeFactory(SPEC, success_step, nan_step)(), SuccessReward(), worker_id, RUN_SEED)
    created.reset()
    return created


def run_until_end(w: Worker) -> StepReply:
    for _ in range(FAKE_HORIZON + 1):
        reply = w.step(ZERO_ACTION)
        if reply.cause != EndCause.NONE:
            return reply
    raise AssertionError("the episode did not end within the horizon")


def scene_seed(observation: NDArray[np.float64] | NDArray[np.float32] | bytes) -> int:
    values = from_wire(observation) if isinstance(observation, bytes) else observation
    return int(values[SCENE_SEED_ENTRY])


def test_two_autoresets_give_different_scenes_and_the_same_run_seed_repeats_them() -> None:
    def scenes(w: Worker) -> list[int]:
        seen = [scene_seed(w.reset())]
        for _ in range(2):
            seen.append(scene_seed(run_until_end(w).observation))
        return seen

    first = scenes(Worker(FakeFactory(SPEC)(), SuccessReward(), 0, RUN_SEED))
    assert len(set(first)) == 3
    assert first == scenes(Worker(FakeFactory(SPEC)(), SuccessReward(), 0, RUN_SEED))
    assert all(not SPEC.seeds.is_excluded(seed) for seed in first)


def test_workers_with_different_ids_see_different_scenes() -> None:
    assert scene_seed(worker(worker_id=0).reset()) != scene_seed(worker(worker_id=1).reset())


def test_horizon_ends_the_episode_as_truncated_without_success() -> None:
    reply = run_until_end(worker())
    assert (reply.cause, reply.episode_length, reply.reward) == (EndCause.HORIZON, FAKE_HORIZON, 0.0)


def test_first_success_ends_the_episode_as_terminated_with_reward_one() -> None:
    reply = run_until_end(worker(success_step=2))
    assert (reply.cause, reply.episode_length, reply.reward) == (EndCause.SUCCESS, 2, 1.0)


def test_success_on_the_horizon_step_counts_as_success() -> None:
    assert run_until_end(worker(success_step=FAKE_HORIZON)).cause == EndCause.SUCCESS


def test_final_observation_is_the_ended_episodes_and_the_observation_is_the_new_one() -> None:
    w = worker(success_step=2)
    first_scene = scene_seed(w.reset())
    reply = run_until_end(w)
    assert reply.final_observation is not None
    final = from_wire(reply.final_observation)
    assert (int(final[SCENE_SEED_ENTRY]), int(final[STEP_ENTRY])) == (first_scene, 2)
    new = from_wire(reply.observation)
    assert int(new[STEP_ENTRY]) == 0 and scene_seed(new) != first_scene


def test_an_episode_that_goes_on_has_no_final_observation() -> None:
    reply = worker().step(ZERO_ACTION)
    assert (reply.cause, reply.final_observation, reply.episode_length) == (EndCause.NONE, None, 0)


def test_non_finite_state_ends_the_episode_as_nan_and_the_worker_keeps_running() -> None:
    w = worker(nan_step=3)
    reply = run_until_end(w)
    assert (reply.cause, reply.reward) == (EndCause.NAN, 0.0)
    assert reply.final_observation is not None
    assert int(from_wire(reply.final_observation)[STEP_ENTRY]) == 2  # the last finite observation
    assert int(from_wire(reply.observation)[STEP_ENTRY]) == 0  # reset into a new scene
    assert w.step(ZERO_ACTION).cause == EndCause.NONE


def test_zero_action_reaches_the_simulation_as_mid_range_without_tcp_motion() -> None:
    observation = from_wire(worker().step(ZERO_ACTION).observation)
    side = SPEC.action.sides[0]
    assert observation[FIRST_HAND_TARGET_ENTRY] == pytest.approx((side.ctrl_low[0] + side.ctrl_high[0]) / 2)
    assert observation[FIRST_TCP_DELTA_ENTRY] == 0.0


def test_the_reward_object_decides_the_reward() -> None:
    class StepCounter:
        def __call__(self, view: StepView) -> float:
            return float(view.step)

    w = Worker(FakeFactory(SPEC)(), StepCounter(), 0, RUN_SEED)
    w.reset()
    assert [w.step(ZERO_ACTION).reward for _ in range(3)] == [1.0, 2.0, 3.0]


def test_step_before_reset_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="call reset"):
        Worker(FakeFactory(SPEC)(), SuccessReward(), 0, RUN_SEED).step(ZERO_ACTION)


EVAL_SCENE_SEED = eval_scenes(PICK_BUCKET)[0].scene_seed


def test_reset_to_scene_starts_that_scene_and_leaves_the_training_seed_sequence_alone() -> None:
    plain = worker()
    with_eval = worker()
    assert scene_seed(with_eval.reset_to_scene(EVAL_SCENE_SEED)) == EVAL_SCENE_SEED
    assert scene_seed(run_until_end(with_eval).observation) == scene_seed(run_until_end(plain).observation)
