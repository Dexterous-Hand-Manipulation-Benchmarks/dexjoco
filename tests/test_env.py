import hashlib
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from dexjoco_bench.simulation import INSPIRE, MICROWAVE_COOK, PICK_BUCKET
from dexjoco_bench.upstream import Observation, SimEnv, make_upstream_env

pytestmark = pytest.mark.sim

TASK, MICROWAVE_TASK, HAND = PICK_BUCKET, MICROWAVE_COOK, INSPIRE
SCENE_SEED = 7
STEPS = 10


@pytest.fixture
def no_renderer(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Fail the test if anything constructs a MujocoRenderer; the list records the attempts.

    Upstream's old constructor swallowed the AssertionError raised here, so the list is what proves the attempt.
    """
    constructed: list[str] = []

    def record(self: Any, *args: Any, **kwargs: Any) -> None:
        constructed.append("MujocoRenderer")
        raise AssertionError("an env constructed a MujocoRenderer without rendering being asked")

    monkeypatch.setattr("dexjoco.sim.rendering.MujocoRenderer.__init__", record)
    yield constructed


def hold(env: SimEnv) -> NDArray[np.float64]:
    return env.hold_action()["right"]


def rollout(env: SimEnv) -> list[Observation]:
    obs, _ = env.reset(seed=SCENE_SEED)
    observations = [obs]
    for _ in range(STEPS):
        obs, _, _, _, _ = env.step(hold(env))
        observations.append(obs)
    return observations


def digest(obs: Observation) -> str:
    state = obs["state"]
    return hashlib.md5(b"".join(np.asarray(state[k]).tobytes() for k in sorted(state))).hexdigest()


def test_headless_construct_reset_step(no_renderer: list[str]) -> None:
    env = make_upstream_env(TASK, HAND, SCENE_SEED)
    rollout(env)
    assert no_renderer == []


def test_headless_microwave_construct_and_reset(no_renderer: list[str]) -> None:
    env = make_upstream_env(MICROWAVE_TASK, HAND, SCENE_SEED)
    env.reset(seed=SCENE_SEED)
    assert no_renderer == []


def test_same_scene_seed_gives_identical_observations() -> None:
    first = rollout(make_upstream_env(TASK, HAND, SCENE_SEED))
    second = rollout(make_upstream_env(TASK, HAND, SCENE_SEED))
    assert [digest(o) for o in first] == [digest(o) for o in second]


def test_observation_space_contains_observation() -> None:
    env = make_upstream_env(TASK, HAND, SCENE_SEED)
    for obs in rollout(env):
        assert env.observation_space.contains(obs)
