"""What differs between tasks on the simulator side: the objects behind the privileged observation, the progress
measures and the discount. Runs only where mujoco and upstream are installed (it reads upstream's private attributes).
"""

# pyright: reportPrivateUsage=false

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any, ClassVar, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from dexjoco_env.progress import ProgressSample
from dexjoco_env.simulation import MICROWAVE_COOK, PICK_BUCKET
from dexjoco_env.spec import Aggregate, ProgressMeasure
from dexjoco_env.upstream import BucketEnv, Data, MicrowaveEnv, Model, SimEnvInternals, address

Reader = Callable[[], NDArray[np.float64]]

# One discount for all methods on a task, inside the 0.995-0.999 range proposed because 0.99 sees only ~100 of
# 1200 steps.
BUCKET_GAMMA = 0.997
# Upstream's demos of this task take 470 steps (Inspire) and a median of 631 (Allegro) of 1100: a longer effective
# horizon than for the bucket (rl-expert suggestion).
MICROWAVE_GAMMA = 0.998

SINGLE_ARM_SIDE = "right"  # upstream's single-arm tasks use only the right arm (benchmark6/environments.py:51)

# Upstream's `_compute_success` of the pick bucket base env: the food sensor and the eight corner sites of the bucket.
FOOD_SENSOR = "boxed_food_0_pos"
FOOD_BODY = "boxed_food_0"
BUCKET_CORNER_SITES = tuple(f"bucket_ref_{i}" for i in range(8))
BUCKET_MEASURES = (
    # The wrist flange (upstream's `attachment_site`, the one its TCP deltas move), not the fingertips: it stays
    # about a hand's length from the food while the fingers close on it.
    ProgressMeasure("min_wrist_food_distance", Aggregate.MIN),
    # The table height varies per scene, so the food's world z is not comparable between scenes; its rise is.
    ProgressMeasure("max_food_rise", Aggregate.MAX),  # m, food z minus its z at reset
    ProgressMeasure("hand_food_contact", Aggregate.MAX),  # a geom of the hand touches a geom of the food
    # The rise counted only at steps where a hand geom touches the food: a food that was knocked off the table
    # or pushed up a ramp without being held does not count (0 where there is no contact).
    ProgressMeasure("max_food_rise_in_hand", Aggregate.MAX),
    ProgressMeasure("food_in_bucket", Aggregate.MAX),  # upstream's `inside` test of its success predicate
    ProgressMeasure("max_bucket_lift", Aggregate.MAX),  # rise of the bucket bottom since reset; success: 0.15
    # The thumb and at least one other finger press against each other on the food (`ContactKind.GRASP`).
    ProgressMeasure("hand_food_grasp", Aggregate.MAX),
)

# Margin of the hot dog's inside test in upstream's microwave `_compute_success`.
HOT_DOG_INSIDE_MARGIN = 0.01
START_BUTTON_GEOM = "start_button"
MICROWAVE_BODY = "microwave_object"
HOT_DOG_BODY = "hot_dog"
HOT_DOG_SENSOR = "hot_dog_pos"
DOOR_BODY = "door"  # with its handle
# The interior box of the microwave in its own frame, as in upstream's `hot_dog_inside_microwave`.
INTERIOR_SITES = ("int_p0", "int_px", "int_py", "int_pz")
MICROWAVE_MEASURES = (
    ProgressMeasure("max_door_angle", Aggregate.MAX),  # rad, the door's joint runs from 0 (closed) to -1.6 (open)
    ProgressMeasure("hot_dog_inside", Aggregate.MAX),  # upstream's `inside` test of its success predicate
    ProgressMeasure("button_contact", Aggregate.MAX),  # something touches the start button
    # The wrist flange (as for the bucket) of the nearer side to the hot dog's position sensor.
    ProgressMeasure("min_hand_hotdog_distance", Aggregate.MIN),
    ProgressMeasure("hand_hotdog_contact", Aggregate.MAX),  # a geom of either hand touches a geom of the hot dog
    # Rise of the hot dog since reset, counted only at steps where a hand touches it (0 elsewhere).
    ProgressMeasure("max_hotdog_rise_in_hand", Aggregate.MAX),
    # Distance of the hot dog's position to the centre of the interior box (not zero inside it).
    ProgressMeasure("min_hotdog_cavity_distance", Aggregate.MIN),
    ProgressMeasure("hand_door_contact", Aggregate.MAX),  # a geom of either hand touches the door or its handle
)


class HandPart(IntEnum):
    PALM = 0
    THUMB = 1
    INDEX = 2
    MIDDLE = 3
    RING = 4
    PINKY = 5


# The Inspire hand has no separate palm body: its mount body carries the wrist adapter and the palm base link. The
# other parts are the bodies of the fingers' links, named after them.
PART_BY_BODY_NAME_FRAGMENT = (
    ("_mount", HandPart.PALM),
    ("thumb", HandPart.THUMB),
    ("index", HandPart.INDEX),
    ("middle", HandPart.MIDDLE),
    ("ring", HandPart.RING),
    ("pinky", HandPart.PINKY),
)
OPPOSING_FINGERS = (HandPart.INDEX, HandPart.MIDDLE, HandPart.RING, HandPart.PINKY)


# Two contacts press against each other when their normals, pointing from the hand into the food, oppose: a dot
# product near -1. Measured on the demos' lifted grasp steps (-1.0) against food pinned on the table by a thumb
# pressing down and a finger pushing sideways (median 0.0, minimum -0.1).
OPPOSED_NORMAL_DOT_MAX = -0.5


@dataclass(frozen=True)
class FoodContact:
    """One contact between a part of the hand and the food."""

    part: HandPart
    normal: NDArray[np.float64]  # unit vector from the hand geom to the food geom


class ContactKind(Enum):
    """How the hand touches the food at one step, from which parts of the hand do."""

    GRASP = "grasp"  # the thumb and at least one other finger, pressing against each other
    NOT_OPPOSED = "not_opposed"  # the thumb and another finger, but no pair of them presses against each other
    PALM_ONLY = "palm_only"
    FINGERS_WITHOUT_THUMB = "fingers_no_thumb"
    OTHER = "other"  # the thumb alone, with or without the palm; or no contact


def classify(contacts: Sequence[FoodContact]) -> ContactKind:
    """The kind of contact from the hand's contacts with the food."""
    thumb = [c for c in contacts if c.part is HandPart.THUMB]
    fingers = [c for c in contacts if c.part in OPPOSING_FINGERS]
    palm = any(c.part is HandPart.PALM for c in contacts)
    if thumb and fingers:
        opposed = any(t.normal @ f.normal < OPPOSED_NORMAL_DOT_MAX for t in thumb for f in fingers)
        return ContactKind.GRASP if opposed else ContactKind.NOT_OPPOSED
    if palm and not thumb and not fingers:
        return ContactKind.PALM_ONLY
    if fingers and not thumb:
        return ContactKind.FINGERS_WITHOUT_THUMB
    return ContactKind.OTHER


def hand_part_of_geoms(model: Model, hand_geoms: NDArray[np.bool_]) -> NDArray[np.int_]:
    """The `HandPart` of every hand geom by the name of its body, -1 for the other geoms."""
    part_of_geom = np.full(model.ngeom, -1)
    for geom in np.flatnonzero(hand_geoms):
        body_name = model.body(int(model.geom_bodyid[geom])).name
        parts = [part for fragment, part in PART_BY_BODY_NAME_FRAGMENT if fragment in body_name]
        if not parts:
            raise ValueError(
                f"Hand body {body_name!r} matches no hand part, so a grasp cannot be told from its contacts. "
                "Extend PART_BY_BODY_NAME_FRAGMENT."
            )
        part_of_geom[geom] = parts[0]
    return part_of_geom


def food_contacts(
    data: Data, part_of_geom: NDArray[np.int_], hand_geoms: NDArray[np.bool_], food_geoms: NDArray[np.bool_]
) -> list[FoodContact]:
    """The contacts with distance <= 0 between a hand geom and a food geom (the test of `_in_contact`)."""
    contacts: list[FoodContact] = []
    pairs = data.contact
    for index in np.flatnonzero(pairs.dist[: data.ncon] <= 0.0):
        first, second = int(pairs.geom1[index]), int(pairs.geom2[index])
        # MuJoCo's contact normal points from geom1 to geom2, and geom1 is not always the hand's.
        for hand, food, sign in ((first, second, 1.0), (second, first, -1.0)):
            if hand_geoms[hand] and food_geoms[food]:
                contacts.append(FoodContact(HandPart(part_of_geom[hand]), sign * pairs.frame[index, :3]))
    return contacts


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

    def start_episode(self) -> None:
        """Called after every reset, for the measures that compare with the state at reset."""
        ...

    def progress(self) -> ProgressSample:
        """One value per measure after the step, from the live data and the way upstream's success test reads it.

        Like upstream's success test it reads the sensors after `mj_step`, which holds the values of the step's last
        substep start (one substep, 2 ms, behind the state); the contacts are those of that substep.
        """
        ...


class BucketReadouts:
    gamma: ClassVar[float] = BUCKET_GAMMA
    # Joint names in upstream's pick bucket env: panda_pick_bucket_inspire_base_env.py :276, :434 and :457.
    free_objects: ClassVar[tuple[str, ...]] = ("bucket_root", "boxed_food_0_freejoint")
    articulated: ClassVar[tuple[str, ...]] = ("bucket_joint_0",)
    measures: ClassVar[tuple[ProgressMeasure, ...]] = BUCKET_MEASURES

    def __init__(self, env: SimEnvInternals, shadow: Any) -> None:
        self._env = cast(BucketEnv, env)
        self._shadow = shadow
        model = env._model
        self._corner_sites = [model.site(name).id for name in BUCKET_CORNER_SITES]
        self._hand_geoms = _geoms_of_hands(model, env, (SINGLE_ARM_SIDE,))
        self._food_geoms = model.geom_bodyid == model.body(FOOD_BODY).id
        self._hand_part_of_geom = hand_part_of_geoms(model, self._hand_geoms)
        self._food_z0 = 0.0

    def arm_dofs(self, side: str) -> NDArray[np.int_]:
        return self._env._arm_dof_ids

    def references(self) -> tuple[tuple[str, Reader], ...]:
        # The success test compares the bucket's bottom height with its height at reset (`_bucket_bottom_z0`).
        return (("bucket_bottom_z0", lambda: np.asarray(self._env._bucket_bottom_z0, dtype=np.float64)),)

    def start_episode(self) -> None:
        self._food_z0 = float(self._shadow.sensor(FOOD_SENSOR).data[2])

    def progress(self) -> ProgressSample:
        env = self._env
        data = env._data
        food = np.array(data.sensor(FOOD_SENSOR).data, dtype=np.float64)
        corners = np.array(data.site_xpos[self._corner_sites], dtype=np.float64)
        bottom_rise = data.site_xpos[env._bucket_bottom_site_ids, 2] - env._bucket_bottom_z0
        in_bucket = np.all(food >= corners.min(axis=0)) and np.all(food <= corners.max(axis=0))
        rise = float(food[2] - self._food_z0)
        touching = _in_contact(data, self._hand_geoms, self._food_geoms)
        contacts = food_contacts(data, self._hand_part_of_geom, self._hand_geoms, self._food_geoms)
        return (
            float(np.linalg.norm(data.site_xpos[env._tcp_sites[SINGLE_ARM_SIDE]] - food)),
            rise,
            float(touching),
            rise if touching else 0.0,
            float(in_bucket),
            float(bottom_rise.min()),
            float(classify(contacts) is ContactKind.GRASP),
        )


def _geoms_of_hands(model: Model, env: SimEnvInternals, sides: tuple[str, ...]) -> NDArray[np.bool_]:
    """The hand's geoms: everything below the body that carries the TCP site (`attachment_site`), which is a child of
    the arm's last link, so the Panda arm is not part of it."""
    bodies = (int(model.site_bodyid[env._tcp_sites[side]]) for side in sides)
    return np.any([_geoms_of_bodies_below(model, body) for body in bodies], axis=0)


def _in_contact(data: Data, first_group: NDArray[np.bool_], second_group: NDArray[np.bool_]) -> bool:
    """Any contact with distance <= 0 between a geom of one group and a geom of the other, as upstream's
    `_geom_in_contact`."""
    first, second = data.contact.geom1[: data.ncon], data.contact.geom2[: data.ncon]
    touching = data.contact.dist[: data.ncon] <= 0.0
    forward = first_group[first] & second_group[second]
    backward = second_group[first] & first_group[second]
    return bool(np.any((forward | backward) & touching))


def _geoms_of_bodies_below(model: Model, root_body: int) -> NDArray[np.bool_]:
    """Which geoms belong to the root body or to a body below it in the kinematic tree."""
    below = np.zeros(model.nbody, dtype=bool)
    for body in range(model.nbody):  # parents come before their children in MuJoCo's body order
        below[body] = body == root_body or bool(below[model.body_parentid[body]])
    return below[model.geom_bodyid]


class MicrowaveReadouts:
    gamma: ClassVar[float] = MICROWAVE_GAMMA
    free_objects: ClassVar[tuple[str, ...]] = ("hot_dog_free",)  # microwave env :443
    articulated: ClassVar[tuple[str, ...]] = ("microjoint",)  # the door
    measures: ClassVar[tuple[ProgressMeasure, ...]] = MICROWAVE_MEASURES

    def __init__(self, env: SimEnvInternals, shadow: Any) -> None:
        self._env = cast(MicrowaveEnv, env)
        self._shadow = shadow
        model = env._model
        self._door_qpos = address(model.joint("microjoint").qposadr)
        self._microwave = model.body(MICROWAVE_BODY).id
        self._hand_geoms = _geoms_of_hands(model, env, tuple(env._tcp_sites))
        self._hot_dog_geoms = model.geom_bodyid == model.body(HOT_DOG_BODY).id
        self._door_geoms = model.geom_bodyid == model.body(DOOR_BODY).id
        corners = np.array([model.site(name).pos for name in INTERIOR_SITES])
        self._cavity_centre = (corners.min(axis=0) + corners.max(axis=0)) / 2
        self._hot_dog_z0 = 0.0

    def arm_dofs(self, side: str) -> NDArray[np.int_]:
        return {"right": self._env._panda_right_dof_ids, "left": self._env._panda_left_dof_ids}[side]

    def references(self) -> tuple[tuple[str, Reader], ...]:
        # The microwave is fixed; only its height varies with the table height of the scene (reset :425-427), and the
        # success test reads the hot dog in the microwave's frame.
        return (("microwave_position", lambda: np.array(self._shadow.xpos[self._microwave], dtype=np.float64)),)

    def start_episode(self) -> None:
        self._hot_dog_z0 = float(self._shadow.sensor(HOT_DOG_SENSOR).data[2])

    def progress(self) -> ProgressSample:
        env = self._env
        data = env._data
        hot_dog = np.array(data.sensor(HOT_DOG_SENSOR).data, dtype=np.float64)
        wrists = np.array([data.site_xpos[site] for site in env._tcp_sites.values()])
        hand_touches_hot_dog = _in_contact(data, self._hand_geoms, self._hot_dog_geoms)
        rise = float(hot_dog[2] - self._hot_dog_z0)
        in_microwave_frame = env.world_to_body(MICROWAVE_BODY, hot_dog)
        return (
            0.0 - float(data.qpos[self._door_qpos]),  # not -0.0 for a closed door
            float(env.hot_dog_inside_microwave(margin=HOT_DOG_INSIDE_MARGIN)),
            float(env._geom_in_contact(START_BUTTON_GEOM)),
            float(np.linalg.norm(wrists - hot_dog, axis=1).min()),
            float(hand_touches_hot_dog),
            rise if hand_touches_hot_dog else 0.0,
            float(np.linalg.norm(in_microwave_frame - self._cavity_centre)),
            float(_in_contact(data, self._hand_geoms, self._door_geoms)),
        )


def task_readouts(task: str, env: SimEnvInternals, shadow: Any) -> TaskReadouts:
    if task == PICK_BUCKET:
        return BucketReadouts(env, shadow)
    if task == MICROWAVE_COOK:
        return MicrowaveReadouts(env, shadow)
    raise ValueError(f"No observation layout for task {task!r} yet; supported: pick_bucket, bimanual_microwave_cook.")
