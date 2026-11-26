"""The real DexJoCo-X bimanual microwave task (Inspire, both hands) behind the worker protocol."""

import importlib
import sys
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from dexjoco_bench.action_map import home_action, to_native
from dexjoco_bench.eval_protocol import eval_scenes
from dexjoco_bench.evaluation import constant_policy, evaluate
from dexjoco_bench.messages import EndCause
from dexjoco_bench.mujoco_sim import MujocoSimulation
from dexjoco_bench.pool import DexJocoVecEnv
from dexjoco_bench.reward import SuccessReward
from dexjoco_bench.simulation import INSPIRE, MICROWAVE_COOK, NativeAction, UpstreamFactory
from dexjoco_bench.upstream import address
from dexjoco_bench.upstream_tasks import INTERIOR_SITES, MICROWAVE_GAMMA
from dexjoco_bench.worker import Worker

from .state_comparison import assert_state_block_equals_upstream_runtime

pytestmark = pytest.mark.sim

mujoco: Any = importlib.import_module("mujoco")  # untyped library

TASK, HAND = MICROWAVE_COOK, INSPIRE
SIDES = ("right", "left")
ARM_JOINTS = 7
HAND_ACTUATORS = 6
EXPECTED_MEASURES = [
    "max_door_angle",
    "hot_dog_inside",
    "button_contact",
    "min_hand_hotdog_distance",
    "hand_hotdog_contact",
    "max_hotdog_rise_in_hand",
    "min_hotdog_cavity_distance",
    "hand_door_contact",
]
DOOR_ANGLE_AT, INSIDE, BUTTON, HAND_DISTANCE, HAND_HOTDOG_CONTACT, RISE_IN_HAND, CAVITY_DISTANCE, DOOR_CONTACT = range(
    len(EXPECTED_MEASURES)
)
NEAR = 0.05  # m, a hot dog this far from a wrist
SENSOR_OFFSET = 2e-3  # m; the hot dog's position sensor is a site about 1 mm off its body's origin
HORIZON = 1100
DOOR_ANGLE = 0.5  # rad, opens towards negative qpos
POOL_STEPS = 5
ACTION_SCALE = 0.3
BUTTON_APPROACH = -0.03  # m from the button, along the microwave's y axis (towards the user): the hand just touches it
IK_STEPS, IK_GAIN, IK_TOLERANCE = 300, 0.5, 1e-3  # the iteration that moves the wrist flange onto the target


@pytest.fixture(scope="module")
def simulation() -> MujocoSimulation:
    return MujocoSimulation(TASK, HAND)


def zero_action(simulation: MujocoSimulation) -> NativeAction:
    return to_native(simulation.spec.action, np.zeros(simulation.spec.action.dim))


def test_the_spec_has_both_sides_with_the_bimanual_bounds_and_the_task_discount(simulation: MujocoSimulation) -> None:
    spec = simulation.spec
    assert [side.side for side in spec.action.sides] == list(SIDES)
    assert spec.action.dim == len(SIDES) * (6 + HAND_ACTUATORS)
    assert (spec.action.max_translation, spec.action.max_rotation) == (0.08, 0.30)  # environments.py:109-110
    assert (spec.horizon, spec.gamma) == (HORIZON, MICROWAVE_GAMMA)
    assert [m.name for m in spec.progress] == EXPECTED_MEASURES


def test_the_state_block_holds_both_sides_and_equals_upstream_runtime_state(simulation: MujocoSimulation) -> None:
    assert_state_block_equals_upstream_runtime(simulation, simulation.spec.seeds.train_start + 1)


def test_proprioception_holds_the_arm_joints_of_both_sides_right_first(simulation: MujocoSimulation) -> None:
    observation = simulation.reset(simulation.spec.seeds.train_start + 2)
    for _ in range(3):
        observation = simulation.step(zero_action(simulation)).observation
    env = simulation._env  # pyright: ignore[reportPrivateUsage]
    joints = [env._model.joint(f"joint{k}_{side}") for side in SIDES for k in range(1, ARM_JOINTS + 1)]  # pyright: ignore[reportPrivateUsage]
    observed = simulation.spec.observation
    expected_qpos = [env._data.qpos[address(joint.qposadr)] for joint in joints]  # pyright: ignore[reportPrivateUsage]
    expected_qvel = [env._data.qvel[address(joint.dofadr)] for joint in joints]  # pyright: ignore[reportPrivateUsage]
    assert np.array_equal(observation[observed.slice_of("arm_qpos")], expected_qpos)
    assert np.array_equal(observation[observed.slice_of("arm_qvel")], expected_qvel)
    assert observed.slice_of("hand_qvel").stop - observed.slice_of("hand_qvel").start == len(SIDES) * 12


def test_the_privileged_block_holds_the_hot_dog_the_door_and_the_microwave_height(simulation: MujocoSimulation) -> None:
    observed = simulation.spec.observation
    privileged = [block.name for block in observed.blocks if block.privileged]
    assert privileged == ["hot_dog_free_pose", "hot_dog_free_velocity", "microjoint", "microwave_position"]
    observation = simulation.reset(simulation.spec.seeds.train_start + 3)
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    data = env._data
    hot_dog = observation[observed.slice_of("hot_dog_free_pose")]
    assert np.allclose(hot_dog[:3], env._hot_dog_ori_pose[:3])  # the pose upstream sets at reset
    assert abs(np.dot(hot_dog[3:], env._hot_dog_ori_pose[3:])) == pytest.approx(1.0)
    assert np.array_equal(observation[observed.slice_of("microjoint")], [0.0, 0.0])  # closed and at rest
    microwave = data.body("microwave_object").xpos
    assert np.allclose(observation[observed.slice_of("microwave_position")], microwave, atol=1e-9)


def progress_after_forward(simulation: MujocoSimulation) -> tuple[float, ...]:
    env = simulation._env  # pyright: ignore[reportPrivateUsage]
    mujoco.mj_forward(env._model, env._data)  # pyright: ignore[reportPrivateUsage]
    return simulation._task.progress()  # pyright: ignore[reportPrivateUsage]


def test_progress_at_rest_is_a_closed_door_and_nothing_inside_or_pressed(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 4)
    progress = simulation.step(zero_action(simulation)).progress
    assert progress[DOOR_ANGLE_AT] == 0.0 and progress[INSIDE] == 0.0 and progress[BUTTON] == 0.0
    assert progress[HAND_HOTDOG_CONTACT] == 0.0 and progress[RISE_IN_HAND] == 0.0 and progress[DOOR_CONTACT] == 0.0


def test_progress_reports_the_door_angle(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 5)
    env = simulation._env  # pyright: ignore[reportPrivateUsage]
    env._data.qpos[address(env._model.joint("microjoint").qposadr)] = -DOOR_ANGLE  # pyright: ignore[reportPrivateUsage]
    assert progress_after_forward(simulation)[0] == pytest.approx(DOOR_ANGLE)


def test_progress_agrees_with_upstreams_inside_test_for_a_hot_dog_in_the_microwave(
    simulation: MujocoSimulation,
) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 6)
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    model, data = env._model, env._data
    corners = np.array([model.site(name).pos for name in INTERIOR_SITES])
    centre_local = (corners.min(axis=0) + corners.max(axis=0)) / 2
    body = data.body("microwave_object")
    centre = body.xpos + body.xmat.reshape(3, 3) @ centre_local
    data.qpos[address(model.joint("hot_dog_free").qposadr) : address(model.joint("hot_dog_free").qposadr) + 3] = centre
    assert progress_after_forward(simulation)[1] == 1.0
    assert env.hot_dog_inside_microwave(margin=0.01)
    assert env._compute_success() == (progress_after_forward(simulation)[2] == 1.0)  # door closed, no button contact


def test_progress_reports_a_contact_with_the_start_button(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 7)
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    model, data = env._model, env._data
    qpos = address(model.joint("hot_dog_free").qposadr)
    data.qpos[qpos : qpos + 3] = data.geom("start_button").xpos
    assert progress_after_forward(simulation)[2] == 1.0
    data.qpos[qpos + 2] += 0.5
    assert progress_after_forward(simulation)[2] == 0.0


def test_two_workers_step_the_bimanual_task_and_log_its_progress_under_the_spec_names() -> None:
    env = DexJocoVecEnv(UpstreamFactory(TASK, HAND), sys.executable, num_envs=2, run_seed=1)
    try:
        assert env.spec.action.dim == 24
        obs = env.reset()[0]
        info: dict[str, Any] = {}
        assert obs.shape == (2, env.spec.observation.dim)
        generator = torch.Generator().manual_seed(0)
        for _ in range(POOL_STEPS):
            obs, _, _, _, info = env.step(ACTION_SCALE * torch.randn(2, env.action_dim, generator=generator))
        assert bool(torch.isfinite(obs).all())
        assert all(measure.name in info["log"] for measure in env.spec.progress)
    finally:
        env.close()


def test_a_wrong_number_of_sides_is_refused(simulation: MujocoSimulation) -> None:
    action: NDArray[np.float64] = np.zeros(6 + HAND_ACTUATORS)
    with pytest.raises(ValueError):
        simulation.step((action,))


def test_the_constant_home_policy_runs_to_the_horizon_without_success_on_two_test_scenes() -> None:
    env = DexJocoVecEnv(UpstreamFactory(TASK, HAND), sys.executable, num_envs=2, run_seed=0)
    try:
        scenes = eval_scenes(TASK)[:2]
        result = evaluate(env, constant_policy(home_action(env.spec.action)), scenes)
        horizon = env.spec.horizon
    finally:
        env.close()
    assert tuple(e.scene for e in result.episodes) == scenes
    assert all(e.steps == horizon and e.end_cause == EndCause.HORIZON and not e.success for e in result.episodes)
    flags = ("max_door_angle", "hot_dog_inside", "button_contact", "hand_hotdog_contact", "hand_door_contact")
    assert all(e.progress[name] == 0.0 for e in result.episodes for name in flags)


def reach(simulation: MujocoSimulation, side: str, target: NDArray[np.float64]) -> None:
    """Move the side's arm so that its wrist flange (the TCP site) is at `target`, by a Jacobian iteration."""
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    model, data = env._model, env._data
    site = env._tcp_sites[side]
    dofs = env._panda_right_dof_ids if side == "right" else env._panda_left_dof_ids
    for _ in range(IK_STEPS):
        error = target - data.site_xpos[site]
        if np.linalg.norm(error) < IK_TOLERANCE:
            break
        jacobian = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacobian, None, site)
        data.qpos[dofs] += IK_GAIN * np.linalg.pinv(jacobian[:, dofs]) @ error
        mujoco.mj_forward(model, data)


def put_hot_dog_in_the_cavity_and_a_hand_on_the_start_button(simulation: MujocoSimulation) -> None:
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    model, data = env._model, env._data
    microwave = data.body("microwave_object")
    rotation = microwave.xmat.reshape(3, 3).copy()
    button = data.geom("start_button").xpos + rotation @ [0.0, BUTTON_APPROACH, 0.0]
    reach(simulation, "right", button)
    corners = np.array([model.site(name).pos for name in INTERIOR_SITES])
    centre = microwave.xpos + rotation @ ((corners.min(axis=0) + corners.max(axis=0)) / 2)
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, rotation.ravel())  # the hot dog lies along the microwave's x axis
    hot_dog = model.joint("hot_dog_free")
    qpos = address(hot_dog.qposadr)
    data.qpos[qpos : qpos + 3] = centre
    data.qpos[qpos + 3 : qpos + 7] = quaternion
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def test_a_hot_dog_inside_a_closed_microwave_with_a_hand_on_the_start_button_is_a_success_through_the_worker() -> None:
    simulation = MujocoSimulation(TASK, HAND)
    worker = Worker(simulation, SuccessReward(), worker_id=0, run_seed=0)
    worker.reset()
    put_hot_dog_in_the_cavity_and_a_hand_on_the_start_button(simulation)
    reply = worker.step(home_action(simulation.spec.action))
    assert reply.cause == EndCause.SUCCESS and reply.reward == 1.0


def test_the_same_state_with_the_door_open_is_not_a_success() -> None:
    simulation = MujocoSimulation(TASK, HAND)
    worker = Worker(simulation, SuccessReward(), worker_id=0, run_seed=0)
    worker.reset()
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    env._data.qpos[address(env._model.joint("microjoint").qposadr)] = -DOOR_ANGLE  # pyright: ignore[reportPrivateUsage]
    put_hot_dog_in_the_cavity_and_a_hand_on_the_start_button(simulation)
    reply = worker.step(home_action(simulation.spec.action))
    assert reply.cause == EndCause.NONE and reply.reward == 0.0


def place_hot_dog(simulation: MujocoSimulation, position: NDArray[np.float64]) -> None:
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    joint = env._model.joint("hot_dog_free")
    qpos = address(joint.qposadr)
    env._data.qpos[qpos : qpos + 3] = position
    env._data.qvel[address(joint.dofadr) : address(joint.dofadr) + 6] = 0.0
    mujoco.mj_forward(env._model, env._data)


def wrist(simulation: MujocoSimulation, side: str) -> NDArray[np.float64]:
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    return np.array(env._data.site_xpos[env._tcp_sites[side]])


def test_the_hand_distance_is_to_the_nearer_wrist_of_the_two_sides(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 8)
    assert np.linalg.norm(wrist(simulation, "right") - wrist(simulation, "left")) > 2 * NEAR
    for side in SIDES:
        place_hot_dog(simulation, wrist(simulation, side) + [0.0, 0.0, NEAR])
        assert progress_after_forward(simulation)[HAND_DISTANCE] == pytest.approx(NEAR, abs=SENSOR_OFFSET)


def test_a_hot_dog_inside_a_hand_geom_is_in_contact_with_the_hand_and_counts_its_rise_there(
    simulation: MujocoSimulation,
) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 9)
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    readouts: Any = simulation._task  # pyright: ignore[reportPrivateUsage]
    start_z = float(env._data.sensor("hot_dog_pos").data[2])
    geoms = np.flatnonzero(readouts._hand_geoms & (env._model.geom_contype > 0))  # pyright: ignore[reportPrivateUsage]
    place_hot_dog(simulation, np.array(env._data.geom_xpos[geoms[len(geoms) // 2]]))
    progress = progress_after_forward(simulation)
    assert progress[HAND_HOTDOG_CONTACT] == 1.0
    assert progress[RISE_IN_HAND] == pytest.approx(float(env._data.sensor("hot_dog_pos").data[2]) - start_z)
    assert progress[RISE_IN_HAND] > 0.0  # the hand is above the table


def test_a_raised_hot_dog_far_from_both_hands_has_contact_and_rise_in_hand_zero(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 9)
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    place_hot_dog(simulation, np.array(env._data.sensor("hot_dog_pos").data) + [0.0, 0.0, 0.3])
    progress = progress_after_forward(simulation)
    assert progress[HAND_HOTDOG_CONTACT] == 0.0 and progress[RISE_IN_HAND] == 0.0


def test_the_cavity_distance_is_from_the_hot_dog_to_the_centre_of_the_interior_box(
    simulation: MujocoSimulation,
) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 10)
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    model, data = env._model, env._data
    corners = np.array([model.site(name).pos for name in INTERIOR_SITES])
    microwave = data.body("microwave_object")
    rotation = microwave.xmat.reshape(3, 3)
    centre = microwave.xpos + rotation @ ((corners.min(axis=0) + corners.max(axis=0)) / 2)
    place_hot_dog(simulation, centre)
    assert progress_after_forward(simulation)[CAVITY_DISTANCE] == pytest.approx(0.0, abs=SENSOR_OFFSET)
    place_hot_dog(simulation, centre + rotation @ [NEAR, 0.0, 0.0])
    assert progress_after_forward(simulation)[CAVITY_DISTANCE] == pytest.approx(NEAR, abs=SENSOR_OFFSET)


def test_a_hand_on_the_door_handle_is_a_door_contact_and_a_hand_in_the_air_is_not(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 11)
    assert progress_after_forward(simulation)[DOOR_CONTACT] == 0.0
    env: Any = simulation._env  # pyright: ignore[reportPrivateUsage]
    reach(simulation, "right", np.array(env._data.geom("door_handle").xpos))
    assert progress_after_forward(simulation)[DOOR_CONTACT] == 1.0
