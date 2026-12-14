"""The pick bucket progress measures and the success path on the real simulation (Inspire)."""

# pyright: reportPrivateUsage=false

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from dexjoco_env.action_map import home_action, to_native
from dexjoco_env.messages import EndCause
from dexjoco_env.mujoco_sim import MujocoSimulation
from dexjoco_env.progress import ProgressSample
from dexjoco_env.reward import SuccessReward
from dexjoco_env.simulation import INSPIRE, PICK_BUCKET, NativeAction
from dexjoco_env.upstream import address
from dexjoco_env.upstream_tasks import BUCKET_CORNER_SITES, FOOD_BODY, HandPart
from dexjoco_env.worker import Worker

pytestmark = pytest.mark.sim

mujoco: Any = importlib.import_module("mujoco")  # untyped library

TASK, HAND = PICK_BUCKET, INSPIRE
DATA = Path(__file__).parent / "data"
# Simulator states (qpos, qvel and the scene seed) from a demo and from a rollout of a trained policy.
LIFTED_GRASP_STATE = DATA / "lifted_grasp_state.npz"  # the first step of a demo's grasp with the food 2 cm up
FOOD_PINNED_STATE = DATA / "food_pinned_state.npz"  # a thumb and a finger touch the food on the table without opposing
FOOD_JOINT = "boxed_food_0_freejoint"
BUCKET_JOINT = "bucket_root"
SCENES = (1, 2, 3)  # offsets from the first training seed: three table heights
REST_RISE_BOUND = 0.005  # m; the food settles on the table at most this far in the first step
LIFT = 0.2  # m, above the 0.15 that upstream's success test asks of the bucket
EXPECTED_MEASURES = (
    "min_wrist_food_distance",
    "max_food_rise",
    "hand_food_contact",
    "max_food_rise_in_hand",
    "food_in_bucket",
    "max_bucket_lift",
    "hand_food_grasp",
)
WRIST_DISTANCE, FOOD_RISE, CONTACT, RISE_IN_HAND, IN_BUCKET, BUCKET_LIFT, GRASP = range(len(EXPECTED_MEASURES))


@pytest.fixture(scope="module")
def simulation() -> MujocoSimulation:
    return MujocoSimulation(TASK, HAND)


def hold(simulation: MujocoSimulation) -> NativeAction:
    return to_native(simulation.spec.action, home_action(simulation.spec.action))


def place_food(simulation: MujocoSimulation, position: NDArray[np.float64]) -> None:
    """Put the food at `position` at rest, as a teleport between a reset and the next step."""
    env: Any = simulation._env
    joint = env._model.joint(FOOD_JOINT)
    qpos_at, dof_at = address(joint.qposadr), address(joint.dofadr)
    env._data.qpos[qpos_at : qpos_at + 3] = position
    env._data.qvel[dof_at : dof_at + 6] = 0.0
    mujoco.mj_forward(env._model, env._data)


def food_position(simulation: MujocoSimulation) -> NDArray[np.float64]:
    env: Any = simulation._env
    return np.array(env._data.body(FOOD_BODY).xpos, dtype=np.float64)


def test_the_spec_names_the_measures_in_order(simulation: MujocoSimulation) -> None:
    assert tuple(m.name for m in simulation.spec.progress) == EXPECTED_MEASURES


@pytest.mark.parametrize("offset", SCENES)
def test_a_resting_food_has_no_rise_and_no_hand_contact_whatever_the_table_height(
    simulation: MujocoSimulation, offset: int
) -> None:
    simulation.reset(simulation.spec.seeds.train_start + offset)
    progress = simulation.step(hold(simulation)).progress
    assert abs(progress[FOOD_RISE]) < REST_RISE_BOUND
    assert progress[CONTACT] == 0.0 and progress[IN_BUCKET] == 0.0
    assert progress[GRASP] == 0.0


def test_the_rise_is_measured_from_the_food_at_reset(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 4)
    place_food(simulation, food_position(simulation) + [0.0, 0.0, 0.1])
    assert simulation.step(hold(simulation)).progress[FOOD_RISE] == pytest.approx(0.1, abs=0.02)  # it starts falling


def test_a_food_on_its_edge_above_the_table_rises_but_not_in_the_hand(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 4)
    place_food(simulation, food_position(simulation) + [0.0, 0.0, 0.1])
    progress = simulation.step(hold(simulation)).progress
    assert progress[FOOD_RISE] > REST_RISE_BOUND
    assert progress[CONTACT] == 0.0 and progress[RISE_IN_HAND] == 0.0


def test_the_hand_geoms_are_the_inspire_hand_without_the_panda_arm(simulation: MujocoSimulation) -> None:
    env: Any = simulation._env
    model = env._model
    readouts: Any = simulation._task
    bodies = {model.body(int(body)).name for body in model.geom_bodyid[readouts._hand_geoms]}
    assert bodies and all(name.startswith("benchhand_right_") for name in bodies)
    assert not readouts._hand_geoms[model.geom_bodyid == model.body("link7").id].any()


def test_a_food_in_contact_with_a_hand_geom_counts_its_rise_in_the_hand(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 5)
    env: Any = simulation._env
    readouts: Any = simulation._task
    hand_geoms = np.flatnonzero(readouts._hand_geoms & (env._model.geom_contype > 0))
    place_food(simulation, np.array(env._data.geom_xpos[hand_geoms[0]]))
    progress = simulation.step(hold(simulation)).progress
    assert progress[CONTACT] == 1.0
    assert progress[RISE_IN_HAND] == progress[FOOD_RISE]


def test_a_food_inside_a_hand_geom_is_in_contact_and_a_distant_one_is_not(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 5)
    env: Any = simulation._env
    start = food_position(simulation)
    readouts: Any = simulation._task
    hand_geoms = np.flatnonzero(readouts._hand_geoms & (env._model.geom_contype > 0))
    assert len(hand_geoms)
    place_food(simulation, np.array(env._data.geom_xpos[hand_geoms[0]]))
    assert simulation.step(hold(simulation)).progress[CONTACT] == 1.0
    simulation.reset(simulation.spec.seeds.train_start + 5)
    place_food(simulation, start + [0.0, 0.0, 0.3])
    assert simulation.step(hold(simulation)).progress[CONTACT] == 0.0


def test_the_wrist_distance_is_to_the_tcp_site_that_the_actions_move(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 6)
    env: Any = simulation._env
    progress = simulation.step(hold(simulation)).progress
    tcp = np.array(env._data.site_xpos[env._tcp_sites["right"]])
    assert progress[WRIST_DISTANCE] == pytest.approx(np.linalg.norm(tcp - food_position(simulation)), abs=0.01)


def test_a_food_in_a_lifted_bucket_is_a_success_through_the_worker() -> None:
    simulation = MujocoSimulation(TASK, HAND)
    worker = Worker(simulation, SuccessReward(), worker_id=0, run_seed=0)
    worker.reset()
    env: Any = simulation._env
    joint = env._model.joint(BUCKET_JOINT)
    qpos_at = address(joint.qposadr)
    env._data.qpos[qpos_at + 2] += LIFT
    mujoco.mj_forward(env._model, env._data)
    corners = np.array([env._data.site(name).xpos for name in BUCKET_CORNER_SITES])
    place_food(simulation, corners.mean(axis=0))
    reply = worker.step(home_action(simulation.spec.action))
    assert reply.cause == EndCause.SUCCESS and reply.reward == 1.0


def progress_in_state(simulation: MujocoSimulation, state: Path) -> ProgressSample:
    saved = np.load(state)
    simulation.reset(int(saved["seed"]))
    env: Any = simulation._env
    env._data.qpos[:] = saved["qpos"]
    env._data.qvel[:] = saved["qvel"]
    mujoco.mj_forward(env._model, env._data)
    return simulation.progress()


def test_a_demos_lifted_grasp_is_a_grasp(simulation: MujocoSimulation) -> None:
    progress = progress_in_state(simulation, LIFTED_GRASP_STATE)
    assert progress[CONTACT] == 1.0 and progress[RISE_IN_HAND] > 0.02
    assert progress[GRASP] == 1.0


def test_a_thumb_and_a_finger_pushing_the_food_on_the_table_from_different_sides_are_no_grasp(
    simulation: MujocoSimulation,
) -> None:
    progress = progress_in_state(simulation, FOOD_PINNED_STATE)
    assert progress[CONTACT] == 1.0
    assert progress[GRASP] == 0.0


def test_a_food_touching_only_the_palm_is_no_grasp(simulation: MujocoSimulation) -> None:
    simulation.reset(simulation.spec.seeds.train_start + 5)
    env: Any = simulation._env
    readouts: Any = simulation._task
    palm_geoms = np.flatnonzero((readouts._hand_part_of_geom == HandPart.PALM) & (env._model.geom_contype > 0))
    place_food(simulation, np.array(env._data.geom_xpos[palm_geoms[0]]))
    progress = simulation.step(hold(simulation)).progress
    assert progress[CONTACT] == 1.0
    assert progress[GRASP] == 0.0
