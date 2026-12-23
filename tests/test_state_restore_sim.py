"""A saved simulator state continues bitwise as if the simulation had never left it, and a pose is drawn as it was."""

# pyright: reportPrivateUsage=false

import importlib
import pickle
from collections.abc import Iterator
from dataclasses import FrozenInstanceError, dataclass, replace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from dexjoco_env.action_map import home_action, to_native
from dexjoco_env.mujoco_sim import SIMULATION_STATE_FIELDS, MujocoSimulation
from dexjoco_env.simulation import (
    INSPIRE,
    MICROWAVE_COOK,
    PICK_BUCKET,
    NativeAction,
    SimState,
    SimStep,
    SimulationDiverged,
)
from dexjoco_env.spec import TCP_TRANSLATION_DIMS
from dexjoco_env.upstream import address
from dexjoco_env.upstream_tasks import BUCKET_CORNER_SITES

from .test_bucket_sim import BUCKET_JOINT, BUCKET_LIFT, LIFT, place_food
from .test_microwave_sim import put_hot_dog_in_the_cavity_and_a_hand_on_the_start_button

pytestmark = pytest.mark.sim

mujoco: Any = importlib.import_module("mujoco")  # untyped library
MUJOCO_FUNCTIONS = {name: v for name, v in vars(importlib.import_module("mujoco")).items() if callable(v)}

SCENE, OTHER_SCENE = 100_000_021, 100_000_022  # training seeds with different table heights
STEPS = 40
# Before the bucket falls below the success height; before the door is pushed shut; while a hand touches the scene.
CUTS = (1, 20, 35)
DOOR_SPEED = -0.3  # rad/s, opening: the door leaves the success tolerance (0.01 rad) in the first step
FINGER_NOISE = 0.3  # of the action range, around the home posture
HUGE_VELOCITY = 1e12  # above MuJoCo's limit for a plausible velocity (mjMAXVAL = 1e10)
POSE_FIELDS = ("qpos", "mocap_pos", "mocap_quat")


@dataclass(frozen=True)
class Reference:
    """The uninterrupted episode, played without saving; index k of a list belongs to the state after step k + 1."""

    actions: list[NativeAction]
    steps: list[SimStep]
    fields: list[dict[str, NDArray[np.float64]]]  # the live data after the step
    times: list[float]


@dataclass(frozen=True)
class Recording:
    """The same episode played with `save_states`, asking for the state and the pose after every step."""

    steps: list[SimStep]
    states: list[SimState]
    pickled_states: list[bytes]  # pickled when the state was returned
    poses: list[NDArray[np.float64]]


def live_data(simulation: MujocoSimulation) -> Any:
    return simulation._env._data


def start_script(simulation: MujocoSimulation) -> None:
    """Start the scene so that the success changes within the episode: a raised bucket with the food in it falls; the
    door of a microwave with the hot dog in it and a hand on its button swings open until the other hand closes it."""
    simulation.reset(SCENE)
    env: Any = simulation._env
    if simulation.spec.task == MICROWAVE_COOK:
        put_hot_dog_in_the_cavity_and_a_hand_on_the_start_button(simulation)
        env._data.qvel[address(env._model.joint("microjoint").dofadr)] = DOOR_SPEED
        return
    env._data.qpos[address(env._model.joint(BUCKET_JOINT).qposadr) + 2] += LIFT
    mujoco.mj_forward(env._model, env._data)
    place_food(simulation, bucket_centre(simulation))


def bucket_centre(simulation: MujocoSimulation) -> NDArray[np.float64]:
    return np.array([live_data(simulation).site(name).xpos for name in BUCKET_CORNER_SITES]).mean(axis=0)


def scripted_action(simulation: MujocoSimulation, rng: np.random.Generator) -> NativeAction:
    """Noisy fingers; the bucket script drives the hand into the bucket, the microwave script holds the right hand on
    the button and drives the left one into the door."""
    spec, data = simulation.spec, live_data(simulation)
    noise = FINGER_NOISE * rng.uniform(-1.0, 1.0, spec.action.dim)
    native = to_native(spec.action, home_action(spec.action) + noise)
    if spec.task == PICK_BUCKET:
        targets = {"right": bucket_centre(simulation)}
    else:
        right = np.array(data.site_xpos[simulation._env._tcp_sites["right"]])
        targets = {"right": right, "left": np.array(data.geom("door_handle").xpos)}
    for side, action in zip(spec.action.sides, native, strict=True):
        offset = targets[side.side] - data.site_xpos[simulation._env._tcp_sites[side.side]]
        limit = spec.action.max_translation
        action[:TCP_TRANSLATION_DIMS] = np.clip(offset, -limit, limit)
    return native


def hand_touches_something(simulation: MujocoSimulation) -> bool:
    readouts: Any = simulation._task
    contact = live_data(simulation).contact
    return bool(np.any(readouts._hand_geoms[contact.geom1] != readouts._hand_geoms[contact.geom2]))


def play_reference(simulation: MujocoSimulation) -> Reference:
    start_script(simulation)
    rng = np.random.default_rng(0)
    reference = Reference([], [], [], [])
    touched: list[bool] = []
    for _ in range(STEPS):
        action = scripted_action(simulation, rng)
        reference.actions.append(action)
        reference.steps.append(simulation.step(action))
        data = live_data(simulation)
        reference.fields.append({name: np.array(getattr(data, name)) for name in SIMULATION_STATE_FIELDS})
        reference.times.append(float(data.time))
        touched.append(hand_touches_something(simulation))
    # Without these the comparisons below would prove little.
    assert {step.success for step in reference.steps[CUTS[0] :]} == {True, False}
    assert touched[CUTS[-1] - 1], "no hand is in contact at the last cut"
    if simulation.spec.task == PICK_BUCKET:  # else a restore that measures from the restored state would pass
        assert reference.steps[CUTS[0] - 1].progress[BUCKET_LIFT] > LIFT / 2
    return reference


def play_recording(simulation: MujocoSimulation, actions: list[NativeAction]) -> Recording:
    start_script(simulation)
    recording = Recording([], [], [], [])
    for action in actions:
        recording.steps.append(simulation.step(action))
        state = simulation.state()
        recording.states.append(state)
        recording.pickled_states.append(pickle.dumps(state))
        recording.poses.append(simulation.pose())
    return recording


@dataclass(frozen=True)
class Episode:
    plain: MujocoSimulation  # save_states off
    saving: MujocoSimulation
    reference: Reference
    recording: Recording


@pytest.fixture(scope="module", params=(PICK_BUCKET, MICROWAVE_COOK))
def episode(request: pytest.FixtureRequest) -> Iterator[Episode]:
    plain = MujocoSimulation(request.param, INSPIRE)
    saving = MujocoSimulation(request.param, INSPIRE, save_states=True)
    reference = play_reference(plain)
    yield Episode(plain, saving, reference, play_recording(saving, reference.actions))


def visit_another_scene(simulation: MujocoSimulation, actions: list[NativeAction]) -> None:
    simulation.reset(OTHER_SCENE)
    for action in actions[:3]:
        simulation.step(action)


def assert_same_step(step: SimStep, expected: SimStep, where: str) -> None:
    assert np.array_equal(step.observation, expected.observation), f"observation, {where}"
    assert step.progress == expected.progress, f"progress, {where}"
    assert step.success == expected.success, f"success, {where}"


def assert_same_state(state: SimState, expected: SimState) -> None:
    assert (state.time, state.env_step) == (expected.time, expected.env_step)
    assert set(state.fields) == set(expected.fields)
    for name, values in expected.fields.items():
        assert np.array_equal(state.fields[name], values), name


def test_saving_states_and_reading_poses_changes_no_observation_progress_or_success(episode: Episode) -> None:
    for step, (saved, plain) in enumerate(zip(episode.recording.steps, episode.reference.steps, strict=True), 1):
        assert_same_step(saved, plain, f"step {step}")


def test_a_state_holds_the_fields_from_before_the_last_physics_substep(episode: Episode) -> None:
    model: Any = episode.saving._env._model
    for cut in CUTS:
        state, after = episode.recording.states[cut - 1], episode.reference.fields[cut - 1]
        assert set(state.fields) == set(SIMULATION_STATE_FIELDS) and state.env_step == cut
        assert all(values.dtype == np.float64 for values in state.fields.values())
        assert not np.array_equal(state.fields["qpos"], after["qpos"]), "the state after the substep was saved"
        episode.saving.reset(SCENE)  # the scene's masses and heights
        data = mujoco.MjData(model)
        for name, values in state.fields.items():
            getattr(data, name)[:] = values
        data.time = state.time
        mujoco.mj_step(model, data)
        assert data.time == episode.reference.times[cut - 1], "the time is that before the substep"
        for name, values in after.items():
            assert np.array_equal(getattr(data, name), values), f"{name} after repeating the substep of step {cut}"


def test_a_returned_state_is_frozen_and_later_steps_do_not_change_it(episode: Episode) -> None:
    for state, pickled in zip(episode.recording.states, episode.recording.pickled_states, strict=True):
        assert_same_state(state, pickle.loads(pickled))
    with pytest.raises(FrozenInstanceError):
        episode.recording.states[0].env_step = 0  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("save_states", [True, False])
@pytest.mark.parametrize("cut", CUTS)
def test_a_restored_state_continues_bitwise_as_the_uninterrupted_episode(
    episode: Episode, cut: int, save_states: bool
) -> None:
    simulation = episode.saving if save_states else episode.plain
    reference = episode.reference
    visit_another_scene(simulation, reference.actions)
    observation = simulation.restore(SCENE, pickle.loads(episode.recording.pickled_states[cut - 1]))
    at_cut = reference.steps[cut - 1]
    assert np.array_equal(observation, at_cut.observation), "observation of the restored state"
    assert simulation.progress() == at_cut.progress, "progress of the restored state, relative to the scene's reset"
    env: Any = simulation._env
    assert env.env_step == cut, "the horizon counter"
    assert live_data(simulation).time == reference.times[cut - 1]
    if save_states:
        assert_same_state(simulation.state(), episode.recording.states[cut - 1])  # also before the first step
    for step in range(cut + 1, STEPS + 1):
        assert_same_step(simulation.step(reference.actions[step - 1]), reference.steps[step - 1], f"step {step}")
        if save_states:
            assert_same_state(simulation.state(), episode.recording.states[step - 1])


def test_the_fields_with_mj_forward_instead_of_the_repeated_substep_do_not_continue_the_episode(
    episode: Episode,
) -> None:
    """Why `restore` repeats a substep: upstream's controller reads body poses from the start of the last substep."""
    cut = CUTS[1]
    simulation, reference = episode.plain, episode.reference
    env: Any = simulation._env
    for fields in (episode.recording.states[cut - 1].fields, reference.fields[cut - 1]):  # before and after the substep
        simulation.reset(SCENE)
        for name, values in fields.items():
            getattr(env._data, name)[:] = values
        mujoco.mj_forward(env._model, env._data)
        step = simulation.step(reference.actions[cut])
        assert not np.array_equal(step.observation, reference.steps[cut].observation)


def test_state_without_save_states_is_an_error_that_names_the_switch(episode: Episode) -> None:
    episode.plain.reset(SCENE)
    episode.plain.step(episode.reference.actions[0])
    with pytest.raises(RuntimeError, match="save_states"):
        episode.plain.state()


def test_state_before_the_first_step_after_a_reset_is_an_error(episode: Episode) -> None:
    episode.saving.reset(SCENE)
    episode.saving.step(episode.reference.actions[0])
    episode.saving.reset(SCENE)  # the state of the step before must not be returned
    with pytest.raises(RuntimeError, match="reset"):
        episode.saving.state()


def test_after_a_diverged_step_there_is_no_state_and_a_restore_is_exact(episode: Episode) -> None:
    simulation, cut = episode.saving, CUTS[1]
    simulation.reset(SCENE)
    simulation.step(episode.reference.actions[0])
    live_data(simulation).qvel[:] = HUGE_VELOCITY
    with pytest.raises(SimulationDiverged):
        simulation.step(episode.reference.actions[1])
    with pytest.raises(RuntimeError):
        simulation.state()
    observation = simulation.restore(SCENE, episode.recording.states[cut - 1])
    assert np.array_equal(observation, episode.reference.steps[cut - 1].observation)
    assert_same_step(simulation.step(episode.reference.actions[cut]), episode.reference.steps[cut], "after the restore")


def changed_mujoco_functions() -> list[str]:
    return [name for name, function in MUJOCO_FUNCTIONS.items() if getattr(mujoco, name) is not function]


def test_mujocos_functions_are_the_original_ones_after_a_step_and_after_a_step_that_raises(episode: Episode) -> None:
    simulation, action = episode.saving, episode.reference.actions[0]
    simulation.reset(SCENE)
    simulation.step(action)
    assert changed_mujoco_functions() == []
    with pytest.raises(ValueError, match="bounds"):
        simulation.step(tuple(side + 10.0 for side in action))  # refused by upstream before the first substep
    assert changed_mujoco_functions() == []
    live_data(simulation).qvel[:] = HUGE_VELOCITY
    with pytest.raises(SimulationDiverged):
        simulation.step(action)
    assert changed_mujoco_functions() == []


@pytest.mark.parametrize("problem", ["one value too many", "a single value", "a field is missing"])
def test_a_state_that_does_not_fit_the_model_is_refused(episode: Episode, problem: str) -> None:
    """As the state of another task; a single value would be broadcast by numpy without an error."""
    state = episode.recording.states[0]
    qpos = state.fields["qpos"]
    fields = {name: values for name, values in state.fields.items() if name != "qpos"}
    if problem != "a field is missing":
        fields["qpos"] = np.append(qpos, 0.0) if problem == "one value too many" else qpos[:1]
    with pytest.raises(ValueError):
        episode.plain.restore(SCENE, replace(state, fields=fields))


@pytest.mark.parametrize("name", [name for name in SIMULATION_STATE_FIELDS if name != "act"])  # "act" is empty here
def test_a_state_with_a_nan_is_a_divergence_not_a_continuation(episode: Episode, name: str) -> None:
    """MuJoCo itself replaces a bad state by the model's default one and goes on."""
    state = episode.recording.states[0]
    values = state.fields[name].copy()
    values.flat[0] = np.nan
    with pytest.raises(SimulationDiverged):
        episode.plain.restore(SCENE, replace(state, fields={**state.fields, name: values}))
    observation = episode.plain.restore(SCENE, state)  # nothing of the failed restore is left
    assert np.array_equal(observation, episode.reference.steps[0].observation)


def test_a_pose_is_the_current_qpos_and_mocap_pose(episode: Episode) -> None:
    for pose, fields in zip(episode.recording.poses, episode.reference.fields, strict=True):
        assert pose.dtype == np.float64
        assert np.array_equal(pose, np.concatenate([fields[name].ravel() for name in POSE_FIELDS]))


def drawn_positions(simulation: MujocoSimulation, pose: NDArray[np.floating[Any]]) -> dict[str, NDArray[np.float64]]:
    """Body and site positions of the pose in the scene the simulation is in, computed on data of our own."""
    model: Any = simulation._env._model
    data = mujoco.MjData(model)
    start = 0
    for name in POSE_FIELDS:
        target = getattr(data, name)
        target[...] = pose[start : start + target.size].reshape(target.shape)
        start += target.size
    mujoco.mj_forward(model, data)
    return {name: np.array(getattr(data, name)) for name in ("xpos", "site_xpos")}


def test_show_pose_draws_a_recorded_pose_in_its_scene_whatever_was_simulated_or_shown_before(
    episode: Episode, monkeypatch: pytest.MonkeyPatch
) -> None:
    simulation = episode.saving
    poses = [episode.recording.poses[cut - 1].astype(np.float32) for cut in CUTS]  # float32 as an evaluation keeps them
    expected: dict[int, list[dict[str, NDArray[np.float64]]]] = {}
    for scene in (SCENE, OTHER_SCENE):
        episode.plain.reset(scene)
        expected[scene] = [drawn_positions(episode.plain, pose) for pose in poses]
    assert not np.array_equal(expected[SCENE][0]["xpos"], expected[OTHER_SCENE][0]["xpos"])  # the table height
    resets: list[int] = []
    env: Any = simulation._env
    upstream_reset = env.reset

    def counted_reset(*args: Any, **kwargs: Any) -> Any:
        resets.append(kwargs["seed"])
        return upstream_reset(*args, **kwargs)

    def assert_shown(scene: int, index: int) -> None:
        simulation.show_pose(scene, poses[index])
        for name, positions in expected[scene][index].items():
            assert np.array_equal(getattr(live_data(simulation), name), positions), name

    visit_another_scene(simulation, episode.reference.actions)
    monkeypatch.setattr(env, "reset", counted_reset)
    for index in range(len(poses)):
        assert_shown(SCENE, index)
    assert resets == [SCENE], "one reset for all poses of a scene"
    assert_shown(OTHER_SCENE, 0)
    assert_shown(SCENE, 0)
    assert resets == [SCENE, OTHER_SCENE, SCENE]
    visit_another_scene(simulation, episode.reference.actions)
    assert_shown(SCENE, 1)  # SCENE was shown last, but the model now has the other scene's heights


def test_a_shown_pose_cannot_be_stepped_until_a_reset_or_a_restore(episode: Episode) -> None:
    """A pose has no velocities and no controls, so the physics would continue from a state that never was."""
    simulation, reference, cut = episode.saving, episode.reference, CUTS[1]
    start_script(simulation)
    simulation.step(reference.actions[0])
    simulation.show_pose(SCENE, episode.recording.poses[cut - 1])
    with pytest.raises(RuntimeError, match="show_pose"):
        simulation.step(reference.actions[cut])
    simulation.restore(SCENE, episode.recording.states[cut - 1])
    assert_same_step(simulation.step(reference.actions[cut]), reference.steps[cut], "after the restore")
    simulation.show_pose(SCENE, episode.recording.poses[cut - 1])
    start_script(simulation)
    assert_same_step(simulation.step(reference.actions[0]), reference.steps[0], "after the reset")


@pytest.mark.parametrize("length_change", [-1, 1])
def test_show_pose_refuses_a_pose_of_the_wrong_length(episode: Episode, length_change: int) -> None:
    pose = np.resize(episode.recording.poses[0], len(episode.recording.poses[0]) + length_change)
    with pytest.raises(ValueError):
        episode.plain.show_pose(SCENE, pose)
