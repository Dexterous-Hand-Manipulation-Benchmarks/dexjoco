"""The real DexJoCo-X simulation behind the worker protocol. Runs only where mujoco and upstream are installed.

This module reads upstream's private attributes (`SimEnvInternals`): upstream has no public API for them.
"""

# pyright: reportPrivateUsage=false

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dexjoco_bench.eval_protocol import load_protocol
from dexjoco_bench.progress import ProgressSample
from dexjoco_bench.simulation import NativeAction, SimStep, SimulationDiverged
from dexjoco_bench.spec import (
    ActionLayout,
    Aggregate,
    EndSemantics,
    ObsBlock,
    ObservationLayout,
    ProgressMeasure,
    SeedPolicy,
    SideActionLayout,
    TaskSpec,
)
from dexjoco_bench.state_layout import RIGHT_SIDE, STATE_DIM, TCP_SLOT, hand_start, state_mask, tcp_start
from dexjoco_bench.upstream import SimEnvInternals, make_upstream_env

mujoco: Any = importlib.import_module("mujoco")  # untyped library

SIDE = "right"  # single-arm tasks only so far
# One discount for all methods; inside the 0.995-0.999 range proposed because 0.99 sees only ~100 of 1200 steps.
GAMMA = 0.997
# Training scene seeds start above every reserved range (test seeds 10,000,000+, smoke 20,000,000+, demo scenes
# below 200,000); SeedPolicy refuses a start that overlaps one.
TRAIN_SEED_START = 100_000_000
TRAIN_SEED_WIDTH = 1_000_000_000  # numpy seeds must stay below 2**32
# smoke.py seeds a run as base + 100 * task index + hand index.
SMOKE_SEEDS_PER_TASK = 100
# MjData fields that determine the state; the observation is computed on a copy (evaluation/runtime.py observation()).
SIMULATION_STATE_FIELDS = ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "qacc_warmstart")
# MuJoCo resets bad states to the model's defaults itself (upstream does not set mjDSBL_AUTORESET) and only counts a
# warning, so the state is finite again; these counters are the only trace of a divergence.
DIVERGENCE_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
)
# Upstream's success predicate (base env :637-646): the food sensor and the eight corner sites of the bucket.
FOOD_SENSOR = "boxed_food_0_pos"
BUCKET_CORNER_SITES = tuple(f"bucket_ref_{i}" for i in range(8))
BUCKET_MEASURES = (
    ProgressMeasure("min_hand_food_distance", Aggregate.MIN),  # tool centre point to the food
    ProgressMeasure("max_food_height", Aggregate.MAX),  # world z of the food
    ProgressMeasure("food_in_bucket", Aggregate.MAX),  # upstream's `inside` test of its success predicate
    ProgressMeasure("max_bucket_lift", Aggregate.MAX),  # rise of the bucket bottom since reset; success: 0.15
)
FREE_POSE_DIM = 7  # position and quaternion w, x, y, z
FREE_VELOCITY_DIM = 6  # linear, then angular in the world frame


@dataclass(frozen=True, slots=True)
class TaskObjects:
    free: tuple[str, ...]  # free-joint names of the objects whose pose and velocity the privileged block holds
    articulated: tuple[str, ...]  # joints with their own state (handle, door)


# Joint names in upstream's pick bucket env: panda_pick_bucket_inspire_base_env.py :276, :434 and :457.
OBJECTS = {"pick_bucket": TaskObjects(free=("bucket_root", "boxed_food_0_freejoint"), articulated=("bucket_joint_0",))}


def reserved_scene_seeds() -> tuple[tuple[int, int], ...]:
    """Half-open seed ranges that training must not use: official test scenes, smoke runs and demo scenes."""
    protocol = load_protocol()
    planned = importlib.import_module("dexjoco.benchmark6.protocol").planned_scenes()
    smoke_start: int = protocol["smoke_seed_base"]
    smoke_stop = smoke_start + SMOKE_SEEDS_PER_TASK * len(protocol["tasks"])
    seeds = {seed for seeds in protocol["test_scene_seeds"].values() for seed in seeds}
    seeds |= {scene["seed"] for scene in planned}
    return _merged([(seed, seed + 1) for seed in seeds] + [(smoke_start, smoke_stop)])


def _merged(ranges: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for start, stop in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return tuple(merged)


def address(value: NDArray[np.int_]) -> int:
    """A joint's address in qpos or qvel; mujoco returns it as an array with one element."""
    return int(value.item())


def same_hemisphere(quaternion: NDArray[np.float64], reference: NDArray[np.float64]) -> NDArray[np.float64]:
    """q and -q are one rotation; pick the sign with a non-negative dot product with a fixed reference.

    A fixed w >= 0 would flip whole quaternions where w crosses 0, and the TCP and the bucket start close to w = 0.
    """
    return -quaternion if float(quaternion @ reference) < 0 else quaternion


class MujocoSimulation:
    def __init__(self, task: str, hand: str) -> None:
        if task not in OBJECTS:
            raise ValueError(f"No observation layout for task {task!r} yet; supported: {sorted(OBJECTS)}.")
        self._env: SimEnvInternals = make_upstream_env(task, hand, seed=TRAIN_SEED_START)
        self._shadow: Any = mujoco.MjData(self._env._model)
        self._bucket_corners = [self._env._model.site(name).id for name in BUCKET_CORNER_SITES]
        readers = self._readers(OBJECTS[task])
        self._readers_in_order = tuple(read for _, read in readers)
        self.spec = self._spec(task, hand, tuple(block for block, _ in readers))

    def reset(self, scene_seed: int) -> NDArray[np.float64]:
        self._env.reset(seed=scene_seed)
        return self._observation()

    def step(self, action: NativeAction) -> SimStep:
        (arm_action,) = action  # single-arm tasks only so far
        try:
            _, _, _, _, info = self._env.step(arm_action)
        except RuntimeError as error:
            data = self._env._data
            if np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)):
                raise
            raise SimulationDiverged(str(error)) from error
        self._raise_if_mujoco_reset_the_state()
        return SimStep(self._observation(), bool(info["succeed"]), self._progress())

    def _progress(self) -> ProgressSample:
        """Progress after the step, from the live data and the way upstream's success predicate reads it."""
        env = self._env
        data = env._data
        food = np.array(data.sensor(FOOD_SENSOR).data, dtype=np.float64)
        corners = np.array(data.site_xpos[self._bucket_corners], dtype=np.float64)
        bottom_rise = data.site_xpos[env._bucket_bottom_site_ids, 2] - env._bucket_bottom_z0
        in_bucket = np.all(food >= corners.min(axis=0)) and np.all(food <= corners.max(axis=0))
        return (
            float(np.linalg.norm(data.site_xpos[env._tcp_sites[SIDE]] - food)),
            float(food[2]),
            float(in_bucket),
            float(bottom_rise.min()),
        )

    def warning_count(self, warning: Any) -> int:
        """How often MuJoCo raised the warning (a member of `DIVERGENCE_WARNINGS`) since the last reset."""
        data: Any = self._env._data
        return int(data.warning[warning].number)

    def _raise_if_mujoco_reset_the_state(self) -> None:
        """mj_resetData clears the counters, so every reset starts the next episode with all of them at zero."""
        for warning in DIVERGENCE_WARNINGS:
            if self.warning_count(warning):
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

    def _spec(self, task: str, hand: str, blocks: tuple[ObsBlock, ...]) -> TaskSpec:
        env = self._env
        metadata = env.hand_metadata["sides"][SIDE]
        ctrl_range = env._model.actuator_ctrlrange[env._native_ctrl_ids[SIDE]]
        side = SideActionLayout(
            side=SIDE,
            hand_actuators=tuple(metadata["actuator_names"]),
            home=tuple(float(value) for value in metadata["home"]),
            ctrl_low=tuple(float(value) for value in ctrl_range[:, 0]),
            ctrl_high=tuple(float(value) for value in ctrl_range[:, 1]),
        )
        mask = state_mask((len(env._full_hand_qpos[SIDE]),))
        return TaskSpec(
            task=task,
            hand=hand,
            horizon=env._max_episode_steps,
            control_dt=env.contract["control_dt"],
            gamma=GAMMA,
            end_semantics=EndSemantics.SUCCESS_TERMINATES_HORIZON_TRUNCATES,
            action=ActionLayout((side,), env._translation_bound, env._rotation_bound),
            observation=ObservationLayout(blocks, tuple(bool(used) for used in mask)),
            progress=BUCKET_MEASURES,
            seeds=SeedPolicy(reserved_scene_seeds(), TRAIN_SEED_START, TRAIN_SEED_WIDTH),
        )

    def _readers(self, objects: TaskObjects) -> list[tuple[ObsBlock, Callable[[], NDArray[np.float64]]]]:
        """Each observation block with the function that reads it; the list order is the observation order."""
        env = self._env
        model, data, shadow = env._model, env._data, self._shadow
        hand_dofs = np.asarray(
            [address(model.joint(n).dofadr) for n in env.hand_metadata["sides"][SIDE]["state_joint_names"]]
        )
        mask = state_mask((len(env._full_hand_qpos[SIDE]),))
        readers: list[tuple[ObsBlock, Callable[[], NDArray[np.float64]]]] = []
        site = env._tcp_sites[SIDE]
        self._forward()
        tcp_reference = self._tcp_quaternion(site)

        def add(name: str, reader: Callable[[], NDArray[np.float64]], privileged: bool) -> None:
            readers.append((ObsBlock(name, len(reader()), privileged), reader))

        def state() -> NDArray[np.float64]:
            full = np.zeros(STATE_DIM)
            quaternion = same_hemisphere(self._tcp_quaternion(site), tcp_reference)
            start = tcp_start(RIGHT_SIDE)
            full[start : start + TCP_SLOT] = np.r_[shadow.site_xpos[site], quaternion]
            hand_qpos = shadow.qpos[env._full_hand_qpos[SIDE]]
            full[hand_start(RIGHT_SIDE) : hand_start(RIGHT_SIDE) + len(hand_qpos)] = hand_qpos
            return full[mask]

        add("state", state, privileged=False)
        # The arm is pulled towards its home posture in the null space (base env :56-57), so the policy needs the joint
        # positions; the TCP pose alone does not fix them. Upstream indexes qpos with the arm's dof ids too (:392).
        add("arm_qpos", lambda: data.qpos[env._arm_dof_ids].copy(), privileged=False)
        add("arm_qvel", lambda: data.qvel[env._arm_dof_ids].copy(), privileged=False)
        add("hand_qvel", lambda: data.qvel[hand_dofs].copy(), privileged=False)
        for name in objects.free:
            qpos_at, dof_at = address(model.joint(name).qposadr), address(model.joint(name).dofadr)
            add(f"{name}_pose", partial(self._free_pose, qpos_at), privileged=True)
            add(f"{name}_velocity", partial(self._free_velocity, qpos_at, dof_at), privileged=True)
        for name in objects.articulated:
            qpos_at, dof_at = address(model.joint(name).qposadr), address(model.joint(name).dofadr)
            add(name, partial(self._articulated, qpos_at, dof_at), privileged=True)
        # The success test compares the bucket's bottom height with its height at reset (base env :495, :645).
        add("bucket_bottom_z0", lambda: np.asarray(env._bucket_bottom_z0, dtype=np.float64), privileged=True)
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
