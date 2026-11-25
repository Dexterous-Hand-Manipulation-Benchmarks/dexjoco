"""What differs between tasks on the simulator side: the objects behind the privileged observation, the progress
measures and the discount. Runs only where mujoco and upstream are installed (it reads upstream's private attributes).
"""

# pyright: reportPrivateUsage=false

from collections.abc import Callable
from typing import Any, ClassVar, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from dexjoco_bench.progress import ProgressSample
from dexjoco_bench.spec import Aggregate, ProgressMeasure
from dexjoco_bench.upstream import BucketEnv, MicrowaveEnv, SimEnvInternals, address

Reader = Callable[[], NDArray[np.float64]]

# One discount for all methods on a task, inside the 0.995-0.999 range proposed because 0.99 sees only ~100 of
# 1200 steps.
BUCKET_GAMMA = 0.997
# Upstream's demos of this task take 470 steps (Inspire) and a median of 631 (Allegro) of 1100: a longer effective
# horizon than for the bucket (rl-expert suggestion).
MICROWAVE_GAMMA = 0.998

SINGLE_ARM_SIDE = "right"  # upstream's single-arm tasks use only the right arm (benchmark6/environments.py:51)

# Upstream's success predicate (base env :637-646): the food sensor and the eight corner sites of the bucket.
FOOD_SENSOR = "boxed_food_0_pos"
BUCKET_CORNER_SITES = tuple(f"bucket_ref_{i}" for i in range(8))
BUCKET_MEASURES = (
    ProgressMeasure("min_hand_food_distance", Aggregate.MIN),  # tool centre point to the food
    ProgressMeasure("max_food_height", Aggregate.MAX),  # world z of the food
    ProgressMeasure("food_in_bucket", Aggregate.MAX),  # upstream's `inside` test of its success predicate
    ProgressMeasure("max_bucket_lift", Aggregate.MAX),  # rise of the bucket bottom since reset; success: 0.15
)

# Margin of the hot dog's inside test in upstream's success predicate (microwave env :712).
HOT_DOG_INSIDE_MARGIN = 0.01
START_BUTTON_GEOM = "start_button"
MICROWAVE_BODY = "microwave_object"
MICROWAVE_MEASURES = (
    ProgressMeasure("max_door_angle", Aggregate.MAX),  # rad, the door's joint runs from 0 (closed) to -1.6 (open)
    ProgressMeasure("hot_dog_inside", Aggregate.MAX),  # upstream's `inside` test of its success predicate
    ProgressMeasure("button_contact", Aggregate.MAX),  # something touches the start button
)


class TaskReadouts(Protocol):
    """One task's objects, measures and discount; the simulation builds the observation and the spec from them."""

    gamma: ClassVar[float]
    # free-joint names of the objects whose pose and velocity the privileged block holds
    free_objects: ClassVar[tuple[str, ...]]
    articulated: ClassVar[tuple[str, ...]]  # joints with their own state (handle, door)
    measures: ClassVar[tuple[ProgressMeasure, ...]]

    def arm_dofs(self, side: str) -> NDArray[np.int_]:
        """The side's arm joints, which index both qpos and qvel (the arm hinges come before the first free joint)."""
        ...

    def references(self) -> tuple[tuple[str, Reader], ...]:
        """Privileged blocks that are neither joints nor free objects: what the success test compares against."""
        ...

    def progress(self) -> ProgressSample:
        """One value per measure after the step, from the live data and the way upstream's success test reads it."""
        ...


class BucketReadouts:
    gamma: ClassVar[float] = BUCKET_GAMMA
    # Joint names in upstream's pick bucket env: panda_pick_bucket_inspire_base_env.py :276, :434 and :457.
    free_objects: ClassVar[tuple[str, ...]] = ("bucket_root", "boxed_food_0_freejoint")
    articulated: ClassVar[tuple[str, ...]] = ("bucket_joint_0",)
    measures: ClassVar[tuple[ProgressMeasure, ...]] = BUCKET_MEASURES

    def __init__(self, env: SimEnvInternals) -> None:
        self._env = cast(BucketEnv, env)
        self._corner_sites = [env._model.site(name).id for name in BUCKET_CORNER_SITES]

    def arm_dofs(self, side: str) -> NDArray[np.int_]:
        return self._env._arm_dof_ids

    def references(self) -> tuple[tuple[str, Reader], ...]:
        # The success test compares the bucket's bottom height with its height at reset (base env :495, :645).
        return (("bucket_bottom_z0", lambda: np.asarray(self._env._bucket_bottom_z0, dtype=np.float64)),)

    def progress(self) -> ProgressSample:
        env = self._env
        data = env._data
        food = np.array(data.sensor(FOOD_SENSOR).data, dtype=np.float64)
        corners = np.array(data.site_xpos[self._corner_sites], dtype=np.float64)
        bottom_rise = data.site_xpos[env._bucket_bottom_site_ids, 2] - env._bucket_bottom_z0
        in_bucket = np.all(food >= corners.min(axis=0)) and np.all(food <= corners.max(axis=0))
        return (
            float(np.linalg.norm(data.site_xpos[env._tcp_sites[SINGLE_ARM_SIDE]] - food)),
            float(food[2]),
            float(in_bucket),
            float(bottom_rise.min()),
        )


class MicrowaveReadouts:
    gamma: ClassVar[float] = MICROWAVE_GAMMA
    free_objects: ClassVar[tuple[str, ...]] = ("hot_dog_free",)  # microwave env :443
    articulated: ClassVar[tuple[str, ...]] = ("microjoint",)  # the door
    measures: ClassVar[tuple[ProgressMeasure, ...]] = MICROWAVE_MEASURES

    def __init__(self, env: SimEnvInternals, shadow: Any) -> None:
        self._env = cast(MicrowaveEnv, env)
        self._shadow = shadow
        self._door_qpos = address(env._model.joint("microjoint").qposadr)
        self._microwave = env._model.body(MICROWAVE_BODY).id

    def arm_dofs(self, side: str) -> NDArray[np.int_]:
        return {"right": self._env._panda_right_dof_ids, "left": self._env._panda_left_dof_ids}[side]

    def references(self) -> tuple[tuple[str, Reader], ...]:
        # The microwave is fixed; only its height varies with the table height of the scene (reset :425-427), and the
        # success test reads the hot dog in the microwave's frame.
        return (("microwave_position", lambda: np.array(self._shadow.xpos[self._microwave], dtype=np.float64)),)

    def progress(self) -> ProgressSample:
        env = self._env
        return (
            0.0 - float(env._data.qpos[self._door_qpos]),  # not -0.0 for a closed door
            float(env.hot_dog_inside_microwave(margin=HOT_DOG_INSIDE_MARGIN)),
            float(env._geom_in_contact(START_BUTTON_GEOM)),
        )


def task_readouts(task: str, env: SimEnvInternals, shadow: Any) -> TaskReadouts:
    if task == "pick_bucket":
        return BucketReadouts(env)
    if task == "bimanual_microwave_cook":
        return MicrowaveReadouts(env, shadow)
    raise ValueError(f"No observation layout for task {task!r} yet; supported: pick_bucket, bimanual_microwave_cook.")
