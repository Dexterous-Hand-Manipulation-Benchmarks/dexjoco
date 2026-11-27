"""The per-episode progress measures: the tracker, and their way through the worker and the pool."""

import math
import sys

import numpy as np
import pytest
import torch

from dexjoco_bench.fake_sim import (
    BUCKET_LIFT,
    FAKE_LIFT_PER_STEP,
    FAKE_MEASURES,
    FAKE_RISE_PER_STEP,
    FAKE_START_DISTANCE,
    FOOD_IN_BUCKET,
    FOOD_IN_BUCKET_STEP,
    FOOD_RISE,
    HAND_FOOD_CONTACT,
    WRIST_FOOD_DISTANCE,
    FakeFactory,
    fake_spec,
)
from dexjoco_bench.messages import EndCause
from dexjoco_bench.pool import DexJocoVecEnv
from dexjoco_bench.progress import ProgressSample, ProgressTracker
from dexjoco_bench.reward import SuccessReward
from dexjoco_bench.worker import Worker

from .helpers import listed

SPEC = fake_spec()
ZERO_ACTION = np.zeros(SPEC.action.dim, dtype=np.float32)


# The log keys of the progress measures, like every per-episode value in `info["log"]`: NaN in the envs whose episode
# did not end in this step (see `DexJocoVecEnv`).
PROGRESS_LOG_KEYS = tuple(measure.name for measure in FAKE_MEASURES)


def sample(distance: float, rise: float, contact: bool, inside: bool, lift: float) -> ProgressSample:
    return (distance, rise, float(contact), float(inside), lift)


def test_the_summary_keeps_the_best_value_of_each_measure() -> None:
    tracker = ProgressTracker(FAKE_MEASURES)
    tracker.update(sample(0.30, 0.10, False, False, 0.00))
    tracker.update(sample(0.05, 0.40, False, True, 0.20))
    tracker.update(sample(0.20, 0.25, True, False, 0.10))
    progress = tracker.summary()
    assert progress == (0.05, 0.40, 1.0, 1.0, 0.20)  # in the order of the measures


def test_an_episode_without_steps_has_nan_progress_and_a_reset_clears_the_tracker() -> None:
    tracker = ProgressTracker(FAKE_MEASURES)
    assert all(math.isnan(value) for value in tracker.summary())
    tracker.update(sample(1.0, 1.0, True, True, 1.0))
    tracker.reset()
    assert all(math.isnan(value) for value in tracker.summary())


def test_a_sample_with_the_wrong_number_of_values_is_refused() -> None:
    with pytest.raises(ValueError, match="5 measures"):
        ProgressTracker(FAKE_MEASURES).update((1.0,))


def test_the_worker_reports_the_progress_of_the_episode_that_ended() -> None:
    w = Worker(FakeFactory(SPEC, success_step=2)(), SuccessReward(), 0, 1)
    w.reset()
    assert w.step(ZERO_ACTION).progress is None
    reply = w.step(ZERO_ACTION)
    assert reply.cause == EndCause.SUCCESS and reply.progress is not None
    distance, rise, contact, in_bucket, lift = reply.progress
    assert distance == FAKE_START_DISTANCE - 2
    assert rise == 2 * FAKE_RISE_PER_STEP
    assert contact == 1.0  # the fake touches the food from step 2 on
    assert lift == 2 * FAKE_LIFT_PER_STEP
    assert in_bucket == 0.0  # the fake puts the food in the bucket from step 3 on


def test_the_pool_logs_progress_under_fixed_keys_at_the_end_of_an_episode_and_nan_before() -> None:
    env = DexJocoVecEnv(FakeFactory(SPEC, success_step=FOOD_IN_BUCKET_STEP), sys.executable, 2, run_seed=1)
    try:
        env.reset()
        actions = torch.zeros(2, SPEC.action.dim)
        log = env.step(actions)[4]["log"]
        assert all(key in log for key in PROGRESS_LOG_KEYS)
        assert all(bool(torch.isnan(log[key]).all()) for key in PROGRESS_LOG_KEYS)
        env.step(actions)
        log = env.step(actions)[4]["log"]
    finally:
        env.close()
    assert listed(log[WRIST_FOOD_DISTANCE]) == [FAKE_START_DISTANCE - FOOD_IN_BUCKET_STEP] * 2
    assert listed(log[FOOD_IN_BUCKET]) == [1.0, 1.0]
    assert listed(log[HAND_FOOD_CONTACT]) == [1.0, 1.0]  # from step HAND_FOOD_CONTACT_STEP on
    assert math.isclose(listed(log[FOOD_RISE])[0], FOOD_IN_BUCKET_STEP * FAKE_RISE_PER_STEP, rel_tol=1e-6)
    assert math.isclose(listed(log[BUCKET_LIFT])[0], FOOD_IN_BUCKET_STEP * FAKE_LIFT_PER_STEP, rel_tol=1e-6)
