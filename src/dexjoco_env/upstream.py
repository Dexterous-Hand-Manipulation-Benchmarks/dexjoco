"""Typed view of the untyped upstream package (DexJoCo-X benchmark6 environments)."""

import importlib
from typing import Any, Protocol, cast

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

Observation = dict[str, Any]
Info = dict[str, Any]


class SimEnv(Protocol):
    observation_space: gym.spaces.Space[Any]

    def reset(self, *, seed: int | None = None) -> tuple[Observation, Info]: ...

    def step(
        self, action: NDArray[np.float64] | dict[str, NDArray[np.float64]]
    ) -> tuple[Observation, float, bool, bool, Info]: ...

    def hold_action(self) -> dict[str, NDArray[np.float64]]: ...

    def render(self) -> list[NDArray[np.uint8]]: ...  # one image per camera, the front camera first (pixel mode only)


class JointView(Protocol):
    qposadr: NDArray[np.int_]
    dofadr: NDArray[np.int_]


class SiteView(Protocol):
    id: int
    pos: NDArray[np.float64]  # in the frame of the site's body


class BodyView(Protocol):
    id: int


class SensorView(Protocol):
    data: NDArray[np.float64]


class Model(Protocol):
    """The parts of `mujoco.MjModel` that we read (mujoco ships no type stubs)."""

    actuator_ctrlrange: NDArray[np.float64]
    qpos0: NDArray[np.float64]
    ngeom: int
    nbody: int
    geom_bodyid: NDArray[np.int_]
    body_parentid: NDArray[np.int_]
    site_bodyid: NDArray[np.int_]

    def joint(self, name: str, /) -> JointView: ...

    def site(self, name: str, /) -> SiteView: ...

    def body(self, name: str, /) -> BodyView: ...


class ContactView(Protocol):
    geom1: NDArray[np.int_]
    geom2: NDArray[np.int_]
    dist: NDArray[np.float64]


class Data(Protocol):
    """The parts of `mujoco.MjData` that we read."""

    ncon: int
    contact: ContactView

    qpos: NDArray[np.float64]
    qvel: NDArray[np.float64]
    site_xpos: NDArray[np.float64]
    site_xmat: NDArray[np.float64]
    time: float

    def sensor(self, name: str, /) -> SensorView: ...


class SimEnvInternals(SimEnv, Protocol):
    """What `MujocoSimulation` reads of upstream's private state: upstream has no public API for it."""

    _model: Model
    _data: Data
    _translation_bound: float
    _rotation_bound: float
    _max_episode_steps: int
    _native_ctrl_ids: dict[str, NDArray[np.int_]]
    _full_hand_qpos: dict[str, NDArray[np.int_]]
    _tcp_sites: dict[str, int]
    hand_metadata: dict[str, Any]
    contract: dict[str, Any]


class BucketEnv(SimEnvInternals, Protocol):
    _arm_dof_ids: NDArray[np.int_]
    _bucket_bottom_z0: NDArray[np.float64]
    _bucket_bottom_site_ids: list[int]


class MicrowaveEnv(SimEnvInternals, Protocol):
    _panda_right_dof_ids: NDArray[np.int_]
    _panda_left_dof_ids: NDArray[np.int_]

    def hot_dog_inside_microwave(self, margin: float = 0.0) -> bool: ...

    def world_to_body(self, body_name: str, p_world: NDArray[np.float64]) -> NDArray[np.float64]: ...

    def _geom_in_contact(self, target_geom_name: str, dist_threshold: float = 0.0) -> bool: ...


def address(value: NDArray[np.int_]) -> int:
    """A joint's address in qpos or qvel; mujoco returns it as an array with one element."""
    return int(value.item())


def make_upstream_env(task: str, hand: str, seed: int, pixels: bool = False) -> SimEnvInternals:
    """Upstream's environment, state-only unless `pixels` (then its cameras render); `seed` is the scene seed."""
    environments = importlib.import_module("dexjoco.benchmark6.environments")
    return cast(SimEnvInternals, environments.make_env(task, hand, seed=seed, pixels=pixels))
