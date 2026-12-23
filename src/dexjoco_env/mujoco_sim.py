"""The real DexJoCo-X simulation behind the worker protocol. Runs only where mujoco and upstream are installed.

This module reads upstream's private attributes (`SimEnvInternals`): upstream has no public API for them.
"""

# pyright: reportPrivateUsage=false

import importlib
from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dexjoco_env.eval_protocol import SMOKE_SEEDS_PER_TASK, load_protocol, validation_seed_range
from dexjoco_env.progress import ProgressSample
from dexjoco_env.simulation import NativeAction, SimState, SimStep, SimulationDiverged
from dexjoco_env.spec import (
    ActionLayout,
    EndSemantics,
    ObsBlock,
    ObservationLayout,
    SeedPolicy,
    SideActionLayout,
    TaskSpec,
)
from dexjoco_env.state_layout import STATE_DIM, TCP_SLOT, hand_start, state_mask, tcp_start
from dexjoco_env.upstream import SimEnvInternals, address, make_upstream_env
from dexjoco_env.upstream_tasks import Reader, TaskReadouts, task_readouts

mujoco: Any = importlib.import_module("mujoco")  # untyped library

# The order of the sides in the observation, the action and the state layout (`state_layout.py`); upstream's hand
# metadata lists them in this order.
SIDE_ORDERS = (("right",), ("right", "left"))
# Training scene seeds start above every reserved range (test seeds 10,000,000+, smoke 20,000,000+, validation
# 30,000,000+, demo scenes below 200,000); SeedPolicy refuses a start that overlaps one.
TRAIN_SEED_START = 100_000_000
TRAIN_SEED_WIDTH = 1_000_000_000  # numpy seeds must stay below 2**32
# MjData fields that determine the state; the observation is computed on a copy (evaluation/runtime.py observation()).
SIMULATION_STATE_FIELDS = ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "qacc_warmstart")
# MuJoCo resets bad states to the model's defaults itself (upstream does not set mjDSBL_AUTORESET) and only counts a
# warning, so the state is finite again; these counters are the only trace of a divergence.
DIVERGENCE_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
)
FREE_POSE_DIM = 7  # position and quaternion w, x, y, z
FREE_VELOCITY_DIM = 6  # linear, then angular in the world frame


def reserved_scene_seeds() -> tuple[tuple[int, int], ...]:
    """Half-open seed ranges that training must not use: test, smoke, validation and demo scenes."""
    protocol = load_protocol()
    planned = importlib.import_module("dexjoco.benchmark6.protocol").planned_scenes()
    smoke_start = protocol.smoke_seed_base
    smoke_stop = smoke_start + SMOKE_SEEDS_PER_TASK * len(protocol.tasks)
    seeds = {seed for seeds in protocol.test_scene_seeds.values() for seed in seeds}
    seeds |= {scene["seed"] for scene in planned}
    return _merged([(seed, seed + 1) for seed in seeds] + [(smoke_start, smoke_stop), validation_seed_range()])


def _merged(ranges: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for start, stop in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return tuple(merged)


def same_hemisphere(quaternion: NDArray[np.float64], reference: NDArray[np.float64]) -> NDArray[np.float64]:
    """q and -q are one rotation; pick the sign with a non-negative dot product with a fixed reference.

    A fixed w >= 0 would flip whole quaternions where w crosses 0, and the TCP and the bucket start close to w = 0.
    """
    return -quaternion if float(quaternion @ reference) < 0 else quaternion


class MujocoSimulation:
    def __init__(self, task: str, hand: str, save_states: bool = False) -> None:
        """`save_states` copies the state before every physics substep, which `state()` needs."""
        self._save_states = save_states
        self._before_substep: SimState | None = None
        self._shown_scene: int | None = None
        self._env: SimEnvInternals = make_upstream_env(task, hand, seed=TRAIN_SEED_START)
        self._sides = tuple(self._env.hand_metadata["sides"])
        if self._sides not in SIDE_ORDERS:
            raise ValueError(f"{task} has the sides {self._sides}; the state layout supports {SIDE_ORDERS}.")
        self._shadow: Any = mujoco.MjData(self._env._model)
        self._task: TaskReadouts = task_readouts(task, self._env, self._shadow)
        readers = self._readers()
        self._readers_in_order = tuple(read for _, read in readers)
        self.spec = self._spec(task, hand, tuple(block for block, _ in readers))

    def reset(self, scene_seed: int) -> NDArray[np.float64]:
        self._before_substep = None
        self._shown_scene = None
        self._env.reset(seed=scene_seed)
        observation = self._observation()  # also brings the shadow data up to date
        self._task.start_episode()
        return observation

    def step(self, action: NativeAction) -> SimStep:
        if self._shown_scene is not None:
            raise RuntimeError(
                "step() after show_pose(): a drawn pose is no simulation state. Call reset() or restore()."
            )
        try:
            with self._states_before_substeps():
                _, _, _, _, info = self._env.step(dict(zip(self._sides, action, strict=True)))
        except RuntimeError as error:
            self._before_substep = None
            data = self._env._data
            if np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)):
                raise
            raise SimulationDiverged(str(error)) from error
        self._raise_if_mujoco_reset_the_state()
        return SimStep(self._observation(), bool(info["succeed"]), self._task.progress())

    def progress(self) -> ProgressSample:
        return self._task.progress()

    def state(self) -> SimState:
        """The state after the last step, for `restore`."""
        if not self._save_states:
            raise RuntimeError("Build the simulation with save_states=True to save its states.")
        if self._before_substep is None:
            raise RuntimeError(
                "There is no step to save since the last reset (or the last step diverged). The state after a reset is "
                "reset(scene_seed) itself."
            )
        fields = {name: values.copy() for name, values in self._before_substep.fields.items()}
        return SimState(fields, self._before_substep.time, self._env.env_step)

    def restore(self, scene_seed: int, state: SimState) -> NDArray[np.float64]:
        """Continue the scene from a saved state; returns the observation of the step after which it was saved."""
        data = self._env._data
        shapes = {name: getattr(data, name).shape for name in SIMULATION_STATE_FIELDS}
        saved = {name: values.shape for name, values in state.fields.items()}
        if saved != shapes:
            raise ValueError(
                f"The state has the fields {saved}, but {self.spec.task} with {self.spec.hand} needs {shapes}: it was "
                "saved from another task or hand."
            )
        not_finite = [name for name, values in state.fields.items() if not np.all(np.isfinite(values))]
        if not_finite:
            raise SimulationDiverged(f"The state has non-finite values in {not_finite}; no episode continues from it.")
        # The reset brings back what the scene changes in the model (table height, masses) and the reference heights of
        # the progress measures.
        self.reset(scene_seed)
        self._write(state)
        with self._states_before_substeps():
            mujoco.mj_step(self._env._model, data)
        self._raise_if_mujoco_reset_the_state()
        self._env.env_step = state.env_step
        return self._observation()

    @property
    def model(self) -> Any:
        """The `mujoco.MjModel`, for a renderer."""
        return self._env._model

    @property
    def data(self) -> Any:
        """The `mujoco.MjData`, for a renderer."""
        return self._env._data

    def pose(self) -> NDArray[np.float64]:
        data = self._env._data
        return np.concatenate([data.qpos, data.mocap_pos.ravel(), data.mocap_quat.ravel()])

    def show_pose(self, scene_seed: int, pose: NDArray[np.floating[Any]]) -> None:
        """Puts the scene into a pose for drawing. The simulation cannot continue from it; `reset` before stepping."""
        data = self._env._data
        length = len(self.pose())
        if pose.shape != (length,):
            raise ValueError(
                f"The pose has shape {pose.shape}, but {self.spec.task} with {self.spec.hand} needs ({length},): it "
                "was recorded from another task or hand."
            )
        if scene_seed != self._shown_scene:
            self.reset(scene_seed)
            self._shown_scene = scene_seed
        start = 0
        for target in (data.qpos, data.mocap_pos, data.mocap_quat):
            target[...] = pose[start : start + target.size].reshape(target.shape)
            start += target.size
        mujoco.mj_forward(self._env._model, data)

    def _write(self, state: SimState) -> None:
        for name, values in state.fields.items():
            getattr(self._env._data, name)[...] = values
        self._env._data.time = state.time

    @contextmanager
    def _states_before_substeps(self) -> Generator[None, None, None]:
        """Upstream steps the physics inside its own loop, through `mujoco.mj_step`; this looks in before each call.

        It replaces the module's function meanwhile, so no other thread may step a simulation at the same time.
        """
        if not self._save_states:
            yield
            return
        mj_step = mujoco.mj_step
        data = self._env._data

        def copy_and_step(*args: Any) -> None:
            fields = {name: getattr(data, name).copy() for name in SIMULATION_STATE_FIELDS}
            self._before_substep = SimState(fields, data.time, self._env.env_step)
            mj_step(*args)

        mujoco.mj_step = copy_and_step
        try:
            yield
        finally:
            mujoco.mj_step = mj_step

    def warning_count(self, warning: Any) -> int:
        """How often MuJoCo raised the warning (a member of `DIVERGENCE_WARNINGS`) since the last reset."""
        data: Any = self._env._data
        return int(data.warning[warning].number)

    def _raise_if_mujoco_reset_the_state(self) -> None:
        """mj_resetData clears the counters, so every reset starts the next episode with all of them at zero."""
        for warning in DIVERGENCE_WARNINGS:
            if self.warning_count(warning):
                self._before_substep = None
                raise SimulationDiverged(
                    f"MuJoCo reported {warning.name} and reset the state to the model's defaults. "
                    "The simulation diverged; the episode ends as a NaN end."
                )

    def _forward(self) -> None:
        """Fresh forward kinematics on a copy of the state, so the physics' own caches stay untouched."""
        data = self._env._data
        for name in SIMULATION_STATE_FIELDS:
            getattr(self._shadow, name)[:] = getattr(data, name)
        self._shadow.time = data.time
        mujoco.mj_forward(self._env._model, self._shadow)

    def _observation(self) -> NDArray[np.float64]:
        self._forward()
        return np.concatenate([read() for read in self._readers_in_order])

    def _hand_joint_counts(self) -> tuple[int, ...]:
        return tuple(len(self._env._full_hand_qpos[side]) for side in self._sides)

    def _spec(self, task: str, hand: str, blocks: tuple[ObsBlock, ...]) -> TaskSpec:
        env = self._env
        layouts: list[SideActionLayout] = []
        for side in self._sides:
            metadata = env.hand_metadata["sides"][side]
            ctrl_range = env._model.actuator_ctrlrange[env._native_ctrl_ids[side]]
            layouts.append(
                SideActionLayout(
                    side=side,
                    hand_actuators=tuple(metadata["actuator_names"]),
                    home=tuple(float(value) for value in metadata["home"]),
                    ctrl_low=tuple(float(value) for value in ctrl_range[:, 0]),
                    ctrl_high=tuple(float(value) for value in ctrl_range[:, 1]),
                )
            )
        mask = state_mask(self._hand_joint_counts())
        return TaskSpec(
            task=task,
            hand=hand,
            horizon=env._max_episode_steps,
            control_dt=env.contract["control_dt"],
            gamma=self._task.gamma,
            end_semantics=EndSemantics.SUCCESS_TERMINATES_HORIZON_TRUNCATES,
            action=ActionLayout(tuple(layouts), env._translation_bound, env._rotation_bound),
            observation=ObservationLayout(blocks, tuple(bool(used) for used in mask)),
            progress=self._task.measures,
            seeds=SeedPolicy(reserved_scene_seeds(), TRAIN_SEED_START, TRAIN_SEED_WIDTH),
        )

    def _readers(self) -> list[tuple[ObsBlock, Reader]]:
        """Each observation block with the function that reads it; the list order is the observation order.

        The per-side blocks hold the sides one after the other, as the action does.
        """
        env, task = self._env, self._task
        model, data, shadow = env._model, env._data, self._shadow
        sides = self._sides
        hand_dofs = [
            np.asarray([address(model.joint(n).dofadr) for n in env.hand_metadata["sides"][side]["state_joint_names"]])
            for side in sides
        ]
        arm_dofs = [task.arm_dofs(side) for side in sides]
        sites = [env._tcp_sites[side] for side in sides]
        mask = state_mask(self._hand_joint_counts())
        readers: list[tuple[ObsBlock, Reader]] = []
        self._forward()
        tcp_references = [self._tcp_quaternion(site) for site in sites]

        def add(name: str, reader: Reader, privileged: bool) -> None:
            readers.append((ObsBlock(name, len(reader()), privileged), reader))

        def state() -> NDArray[np.float64]:
            full = np.zeros(STATE_DIM)
            for index, (side, site) in enumerate(zip(sides, sites, strict=True)):
                quaternion = same_hemisphere(self._tcp_quaternion(site), tcp_references[index])
                start = tcp_start(index)
                full[start : start + TCP_SLOT] = np.r_[shadow.site_xpos[site], quaternion]
                hand_qpos = shadow.qpos[env._full_hand_qpos[side]]
                full[hand_start(index) : hand_start(index) + len(hand_qpos)] = hand_qpos
            return full[mask]

        add("state", state, privileged=False)
        # The arm is pulled towards its home posture in the null space (base env :56-57), so the policy needs the joint
        # positions; the TCP pose alone does not fix them. Upstream indexes qpos with the arm's dof ids too (:392).
        add("arm_qpos", lambda: np.concatenate([data.qpos[ids] for ids in arm_dofs]), privileged=False)
        add("arm_qvel", lambda: np.concatenate([data.qvel[ids] for ids in arm_dofs]), privileged=False)
        add("hand_qvel", lambda: np.concatenate([data.qvel[ids] for ids in hand_dofs]), privileged=False)
        for name in task.free_objects:
            qpos_at, dof_at = address(model.joint(name).qposadr), address(model.joint(name).dofadr)
            add(f"{name}_pose", partial(self._free_pose, qpos_at), privileged=True)
            add(f"{name}_velocity", partial(self._free_velocity, qpos_at, dof_at), privileged=True)
        for name in task.articulated:
            qpos_at, dof_at = address(model.joint(name).qposadr), address(model.joint(name).dofadr)
            add(name, partial(self._articulated, qpos_at, dof_at), privileged=True)
        for name, reader in task.references():
            add(name, reader, privileged=True)
        return readers

    def _articulated(self, qpos_address: int, dof_address: int) -> NDArray[np.float64]:
        data = self._env._data
        return np.array([data.qpos[qpos_address], data.qvel[dof_address]])

    def _tcp_quaternion(self, site: int) -> NDArray[np.float64]:
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, self._shadow.site_xmat[site])
        return quaternion

    def _free_pose(self, qpos_address: int) -> NDArray[np.float64]:
        """Position and quaternion; the quaternion's sign is the one nearest to the model's default orientation."""
        pose = self._env._data.qpos[qpos_address : qpos_address + FREE_POSE_DIM].copy()
        default = self._env._model.qpos0[qpos_address + 3 : qpos_address + FREE_POSE_DIM]
        pose[3:] = same_hemisphere(pose[3:], default)
        return pose

    def _free_velocity(self, qpos_address: int, dof_address: int) -> NDArray[np.float64]:
        """MuJoCo stores a free joint's angular velocity in the body frame; this returns it in the world frame."""
        data = self._env._data
        velocity = data.qvel[dof_address : dof_address + FREE_VELOCITY_DIM].copy()
        quaternion = data.qpos[qpos_address + 3 : qpos_address + FREE_POSE_DIM]
        world_angular = np.zeros(3)
        mujoco.mju_rotVecQuat(world_angular, velocity[3:], quaternion)
        return np.r_[velocity[:3], world_angular]
