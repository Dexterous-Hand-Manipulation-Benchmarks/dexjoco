"""The real DexJoCo-X simulation (pick bucket, Inspire) behind the worker protocol."""

import importlib
import sys
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from dexjoco_env.action_map import home_action, to_native
from dexjoco_env.eval_protocol import load_protocol, validation_seed_range
from dexjoco_env.mujoco_sim import DIVERGENCE_WARNINGS, MujocoSimulation, reserved_scene_seeds
from dexjoco_env.pool import DexJocoVecEnv
from dexjoco_env.simulation import INSPIRE, PICK_BUCKET, NativeAction, SimulationDiverged, UpstreamFactory
from dexjoco_env.spec import TCP_DELTA_DIMS, SeedPolicy
from dexjoco_env.upstream import address
from dexjoco_env.upstream_tasks import BUCKET_CORNER_SITES

from .state_comparison import assert_state_block_equals_upstream_runtime

pytestmark = pytest.mark.sim

mujoco: Any = importlib.import_module("mujoco")  # untyped library

TASK, HAND = PICK_BUCKET, INSPIRE
RUN_SEED = 3
POOL_STEPS = 50
ACTION_SCALE = 0.3  # small random actions: the hand and arm move, nothing is thrown around
FREE_BODY = "boxed_food_0_freejoint"


@pytest.fixture(scope="module")
def simulation() -> MujocoSimulation:
    return MujocoSimulation(TASK, HAND)


def test_privileged_blocks_come_after_the_proprioceptive_ones(simulation: MujocoSimulation) -> None:
    flags = [block.privileged for block in simulation.spec.observation.blocks]
    assert flags == sorted(flags)
    assert any(flags) and not all(flags)


def test_proprioception_holds_the_seven_arm_joint_positions(simulation: MujocoSimulation) -> None:
    observation = simulation.reset(simulation.spec.seeds.train_start + 4)
    env = simulation._env  # pyright: ignore[reportPrivateUsage]
    block = simulation.spec.observation.slice_of("arm_qpos")
    assert block.stop - block.start == 7
    assert block.stop <= simulation.spec.observation.proprioceptive_dim
    arm = simulation._task.arm_dofs("right")  # pyright: ignore[reportPrivateUsage]
    assert np.array_equal(observation[block], env._data.qpos[arm])  # pyright: ignore[reportPrivateUsage]


def test_state_block_equals_upstream_runtime_state(simulation: MujocoSimulation) -> None:
    assert_state_block_equals_upstream_runtime(simulation, simulation.spec.seeds.train_start + 1)


def rotation_matrix(quaternion: NDArray[np.float64]) -> NDArray[np.float64]:
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def test_free_object_angular_velocity_is_reported_in_the_world_frame(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 2)
    env = simulation._env  # pyright: ignore[reportPrivateUsage]
    joint = env._model.joint(FREE_BODY)  # pyright: ignore[reportPrivateUsage]
    qpos_address, dof_address = address(joint.qposadr), address(joint.dofadr)
    local_angular = np.array([0.3, -0.2, 0.5])
    linear = np.array([0.1, 0.2, -0.3])
    env._data.qvel[dof_address : dof_address + 6] = np.r_[linear, local_angular]  # pyright: ignore[reportPrivateUsage]
    quaternion = env._data.qpos[qpos_address + 3 : qpos_address + 7]  # pyright: ignore[reportPrivateUsage]
    expected = rotation_matrix(quaternion) @ local_angular
    velocity = simulation._free_velocity(qpos_address, dof_address)  # pyright: ignore[reportPrivateUsage]
    assert np.allclose(velocity, np.r_[linear, expected])


RANDOM_POLICY_STEPS = 100
HUGE_VELOCITY = 1e12  # above MuJoCo's limit for a plausible velocity (mjMAXVAL = 1e10)


def zero_action(simulation: MujocoSimulation) -> NativeAction:
    return to_native(simulation.spec.action, np.zeros(simulation.spec.action.dim))


def test_a_huge_velocity_is_a_divergence_although_mujoco_resets_the_state_itself(simulation: MujocoSimulation) -> None:
    seed = simulation.spec.seeds.train_start + 3
    simulation.reset(seed)
    simulation._env._data.qvel[:] = HUGE_VELOCITY  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(SimulationDiverged, match="QVEL"):
        simulation.step(zero_action(simulation))
    # after the divergence a reset gives the same observation as a fresh simulation, and no warning is left
    assert np.array_equal(simulation.reset(seed), MujocoSimulation(TASK, HAND).reset(seed))
    assert not any(simulation.warning_count(name) for name in DIVERGENCE_WARNINGS)
    simulation.step(zero_action(simulation))


def test_random_actions_cover_the_whole_control_range_and_the_home_action_maps_to_the_home_posture(
    simulation: MujocoSimulation,
) -> None:
    side = simulation.spec.action.sides[0]
    env = simulation._env  # pyright: ignore[reportPrivateUsage]
    hand = env._native_ctrl_ids[side.side]  # pyright: ignore[reportPrivateUsage]
    simulation.reset(simulation.spec.seeds.train_start + 5)
    rng = np.random.default_rng(0)
    data: Any = env._data  # pyright: ignore[reportPrivateUsage]
    ctrl: list[NDArray[np.float64]] = []
    for _ in range(RANDOM_POLICY_STEPS):
        simulation.step(to_native(simulation.spec.action, rng.uniform(-1.0, 1.0, simulation.spec.action.dim)))
        ctrl.append(np.array(data.ctrl[hand]))
    low, high = np.asarray(side.ctrl_low), np.asarray(side.ctrl_high)
    margin = 0.1 * (high - low)
    assert np.all(np.min(ctrl, axis=0) <= low + margin) and np.all(np.max(ctrl, axis=0) >= high - margin)
    home = to_native(simulation.spec.action, home_action(simulation.spec.action))[0][TCP_DELTA_DIMS:]
    assert np.allclose(home, side.home, atol=1e-6)  # float32 action


def test_reserved_seeds_cover_the_official_test_smoke_and_demo_scenes(simulation: MujocoSimulation) -> None:
    protocol = load_protocol()
    policy = SeedPolicy(reserved_scene_seeds(), train_start=simulation.spec.seeds.train_start, train_width=1)
    official = [seed for seeds in protocol.test_scene_seeds.values() for seed in seeds]
    assert all(policy.is_excluded(seed) for seed in official)
    assert policy.is_excluded(protocol.smoke_seed_base)


def test_validation_seeds_are_reserved_and_below_the_training_range(simulation: MujocoSimulation) -> None:
    start, stop = validation_seed_range()
    policy = SeedPolicy(reserved_scene_seeds(), train_start=simulation.spec.seeds.train_start, train_width=1)
    assert policy.is_excluded(start) and policy.is_excluded(stop - 1)
    assert stop <= simulation.spec.seeds.train_start


def run_pool(run_seed: int) -> list[torch.Tensor]:
    env = DexJocoVecEnv(UpstreamFactory(TASK, HAND), sys.executable, num_envs=2, run_seed=run_seed)
    try:
        generator = torch.Generator().manual_seed(0)
        trajectory = [env.reset()[0]]
        for _ in range(POOL_STEPS):
            actions = ACTION_SCALE * torch.randn(2, env.action_dim, generator=generator)
            trajectory.append(env.step(actions)[0])
        return trajectory
    finally:
        env.close()


def test_two_workers_for_50_steps_reproduce_with_the_same_run_seed() -> None:
    first, second = run_pool(RUN_SEED), run_pool(RUN_SEED)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    assert not torch.equal(first[0][0], first[0][1])  # two workers, two scenes
    assert not torch.equal(first[0], run_pool(RUN_SEED + 1)[0])


BUCKET_ROOT = "bucket_root"
RAISED = 0.2  # metres; upstream's success needs the bucket's bottom 0.15 m above its start
LIFT_TOLERANCE = 1e-3
MAX_PLAUSIBLE_RISE = 0.005  # metres; a food that nobody touches stays on the table
RESTING_LIFT_BOUND = 0.01  # metres; nobody touches the bucket in 5 steps
MAX_PLAUSIBLE_DISTANCE = 2.0  # metres; the whole workspace is well inside


def test_progress_after_a_few_steps_is_finite_and_plausible(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 6)
    distance, rise, _, _, in_bucket, lift = [simulation.step(zero_action(simulation)) for _ in range(5)][-1].progress
    assert all(np.isfinite([distance, rise, lift]))
    assert 0.0 < distance < MAX_PLAUSIBLE_DISTANCE
    assert abs(rise) < MAX_PLAUSIBLE_RISE
    assert not in_bucket and abs(lift) < RESTING_LIFT_BOUND


def test_progress_agrees_with_upstreams_success_predicate_for_a_raised_bucket_with_food_inside(
    simulation: MujocoSimulation,
) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 7)
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    model, data = env._model, env._data
    assert not env._compute_success()
    bucket, food = model.joint(BUCKET_ROOT), model.joint(FREE_BODY)
    data.qpos[address(bucket.qposadr) + 2] += RAISED
    mujoco.mj_forward(model, data)
    corners = data.site_xpos[[model.site(name).id for name in BUCKET_CORNER_SITES]]
    data.qpos[address(food.qposadr) : address(food.qposadr) + 3] = corners.mean(axis=0)
    mujoco.mj_forward(model, data)
    _, _, _, _, in_bucket, lift = simulation._task.progress()  # pyright: ignore[reportPrivateUsage]
    assert env._compute_success()
    assert in_bucket == 1.0 and lift == pytest.approx(RAISED, abs=LIFT_TOLERANCE)


def test_a_simulation_renders_the_scene_only_when_built_with_pixels(simulation: MujocoSimulation) -> None:
    with pytest.raises(RuntimeError, match="pixels=True"):
        simulation.render()
    rendering = MujocoSimulation(TASK, HAND, pixels=True)
    rendering.reset(validation_seed_range()[0])
    frame = rendering.render()
    assert frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] == 3 and min(frame.shape[:2]) > 1
    assert frame.std() > 1  # a drawn scene, not a flat placeholder
