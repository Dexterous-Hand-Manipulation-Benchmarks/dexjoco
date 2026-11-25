"""A scene reached after a training episode is the scene a fresh upstream environment builds from that seed."""

# pyright: reportPrivateUsage=false

import importlib
from typing import Any

import numpy as np
import pytest

from dexjoco_bench.action_map import to_native
from dexjoco_bench.eval_protocol import eval_scenes
from dexjoco_bench.mujoco_sim import MujocoSimulation
from dexjoco_bench.simulation import INSPIRE, MICROWAVE_COOK, PICK_BUCKET, NativeAction
from dexjoco_bench.upstream import make_upstream_env

pytestmark = pytest.mark.sim

mujoco: Any = importlib.import_module("mujoco")  # untyped library

HAND = INSPIRE
TASKS = (PICK_BUCKET, MICROWAVE_COOK)
TRAINING_STEPS = 30
COMPARED_STEPS = 20
ACTION_SCALE = 0.3  # the arm and hand move, nothing is thrown around
# What a reset sets: the state, the mocap targets and the model arrays that upstream's reset randomises per scene.
DATA_FIELDS = ("qpos", "qvel", "mocap_pos", "mocap_quat")
MODEL_FIELDS = ("body_pos", "geom_size", "geom_friction", "body_mass")


def random_action(simulation: MujocoSimulation, seed: int) -> NativeAction:
    spec = simulation.spec
    return to_native(spec.action, ACTION_SCALE * np.random.default_rng(seed).standard_normal(spec.action.dim))


def assert_same_state(ours: Any, theirs: Any) -> None:
    for name in DATA_FIELDS:
        assert np.array_equal(getattr(ours._data, name), getattr(theirs._data, name)), name
    for name in MODEL_FIELDS:
        assert np.array_equal(getattr(ours._model, name), getattr(theirs._model, name)), name


@pytest.mark.parametrize("task", TASKS)
def test_reset_to_scene_after_a_training_episode_equals_a_fresh_upstream_env(task: str) -> None:
    scene_seed = eval_scenes(task)[0].scene_seed
    simulation = MujocoSimulation(task, HAND)
    simulation.reset(simulation.spec.seeds.train_start + 1)
    for step in range(TRAINING_STEPS):
        simulation.step(random_action(simulation, step))
    simulation.reset(scene_seed)

    fresh: Any = make_upstream_env(task, HAND, seed=scene_seed)
    fresh.reset(seed=scene_seed)
    ours: Any = simulation._env
    assert_same_state(ours, fresh)
    for step in range(COMPARED_STEPS):
        action = random_action(simulation, 1000 + step)
        simulation.step(action)
        fresh.step(dict(zip(simulation._sides, action, strict=True)))
    assert_same_state(ours, fresh)
