"""Which part of the hand touches the food, and whether the touching is a grasp: on synthetic contacts and models."""

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from dexjoco_env.upstream import Data, Model
from dexjoco_env.upstream_tasks import (
    OPPOSING_FINGERS,
    ContactKind,
    FoodContact,
    HandPart,
    classify,
    food_contacts,
    hand_part_of_geoms,
)

HAND_BODY_PREFIX = "benchhand_right_"
HAND_BODIES = (
    ("mount", HandPart.PALM),
    ("native_inspire_thumb_proximal_base", HandPart.THUMB),
    ("native_inspire_thumb_proximal", HandPart.THUMB),
    ("native_inspire_thumb_intermediate", HandPart.THUMB),
    ("native_inspire_thumb_distal", HandPart.THUMB),
    ("native_inspire_index_proximal", HandPart.INDEX),
    ("native_inspire_index_intermediate", HandPart.INDEX),
    ("native_inspire_middle_proximal", HandPart.MIDDLE),
    ("native_inspire_middle_intermediate", HandPart.MIDDLE),
    ("native_inspire_ring_proximal", HandPart.RING),
    ("native_inspire_ring_intermediate", HandPart.RING),
    ("native_inspire_pinky_proximal", HandPart.PINKY),
    ("native_inspire_pinky_intermediate", HandPart.PINKY),
)
DOWN = np.array([0.0, 0.0, -1.0])
UP = np.array([0.0, 0.0, 1.0])
SIDEWAYS = np.array([1.0, 0.0, 0.0])


def contact(part: HandPart, normal: NDArray[np.float64]) -> FoodContact:
    return FoodContact(part, normal)


def model_with_bodies(names: list[str]) -> Model:
    """A model with one geom per body; the last geom is no hand geom's."""

    def body(index: int) -> SimpleNamespace:
        return SimpleNamespace(name=names[index])

    return cast(Model, SimpleNamespace(ngeom=len(names), geom_bodyid=np.arange(len(names)), body=body))


def test_every_body_of_the_inspire_hand_maps_to_its_part() -> None:
    names = [HAND_BODY_PREFIX + name for name, _ in HAND_BODIES]
    hand_geoms = np.array([True] * len(names) + [False])
    parts = hand_part_of_geoms(model_with_bodies([*names, "boxed_food_0"]), hand_geoms)
    assert parts.tolist() == [part for _, part in HAND_BODIES] + [-1]


def test_a_hand_body_that_matches_no_part_is_an_error() -> None:
    with pytest.raises(ValueError, match="wrist_cam"):
        hand_part_of_geoms(model_with_bodies(["wrist_cam"]), np.array([True]))


HAND_GEOM, OTHER_HAND_GEOM, FOOD_GEOM, TABLE_GEOM = range(4)
PART_OF_GEOM = np.array([HandPart.THUMB, HandPart.INDEX, -1, -1])
HAND_GEOMS = np.array([True, True, False, False])
FOOD_GEOMS = np.array([False, False, True, False])


def data_with(*contacts: tuple[int, int, float, NDArray[np.float64]]) -> Data:
    """Contacts as (geom1, geom2, distance, normal from geom1 to geom2)."""
    pairs = SimpleNamespace(
        geom1=np.array([first for first, _, _, _ in contacts]),
        geom2=np.array([second for _, second, _, _ in contacts]),
        dist=np.array([dist for _, _, dist, _ in contacts]),
        frame=np.array([np.concatenate([normal, np.zeros(6)]) for _, _, _, normal in contacts]),
    )
    return cast(Data, SimpleNamespace(ncon=len(contacts), contact=pairs))


def test_the_normal_points_from_the_hand_to_the_food_whichever_geom_comes_first() -> None:
    hand_first = food_contacts(data_with((HAND_GEOM, FOOD_GEOM, 0.0, DOWN)), PART_OF_GEOM, HAND_GEOMS, FOOD_GEOMS)
    food_first = food_contacts(data_with((FOOD_GEOM, HAND_GEOM, 0.0, UP)), PART_OF_GEOM, HAND_GEOMS, FOOD_GEOMS)
    assert [(c.part, c.normal.tolist()) for c in hand_first] == [(HandPart.THUMB, DOWN.tolist())]
    assert [(c.part, c.normal.tolist()) for c in food_first] == [(HandPart.THUMB, DOWN.tolist())]


def test_a_contact_at_positive_distance_or_with_the_table_is_no_food_contact() -> None:
    data = data_with((HAND_GEOM, FOOD_GEOM, 0.001, DOWN), (HAND_GEOM, TABLE_GEOM, -0.001, DOWN))
    assert food_contacts(data, PART_OF_GEOM, HAND_GEOMS, FOOD_GEOMS) == []


def test_a_thumb_and_a_finger_pressing_against_each_other_are_a_grasp() -> None:
    for finger in OPPOSING_FINGERS:
        assert classify([contact(HandPart.THUMB, DOWN), contact(finger, UP)]) is ContactKind.GRASP


def test_a_thumb_and_a_finger_pushing_the_food_the_same_way_or_across_are_no_grasp() -> None:
    assert classify([contact(HandPart.THUMB, DOWN), contact(HandPart.MIDDLE, DOWN)]) is ContactKind.NOT_OPPOSED
    assert classify([contact(HandPart.THUMB, DOWN), contact(HandPart.MIDDLE, SIDEWAYS)]) is ContactKind.NOT_OPPOSED


@pytest.mark.parametrize(("dot", "kind"), [(-0.3, ContactKind.NOT_OPPOSED), (-0.7, ContactKind.GRASP)])
def test_a_grasp_needs_normals_more_than_120_degrees_apart(dot: float, kind: ContactKind) -> None:
    tilted = dot * DOWN + np.sqrt(1 - dot**2) * SIDEWAYS
    assert classify([contact(HandPart.THUMB, DOWN), contact(HandPart.MIDDLE, tilted)]) is kind


def test_one_opposed_pair_among_other_contacts_is_a_grasp() -> None:
    contacts = [contact(HandPart.THUMB, DOWN), contact(HandPart.INDEX, DOWN), contact(HandPart.MIDDLE, UP)]
    assert classify(contacts) is ContactKind.GRASP


def test_the_palm_or_the_fingers_alone_or_the_thumb_alone_are_no_grasp() -> None:
    assert classify([contact(HandPart.PALM, DOWN)]) is ContactKind.PALM_ONLY
    fingers = [contact(HandPart.INDEX, DOWN), contact(HandPart.MIDDLE, UP)]
    assert classify(fingers) is ContactKind.FINGERS_WITHOUT_THUMB
    assert classify([contact(HandPart.PALM, DOWN), contact(HandPart.THUMB, UP)]) is ContactKind.OTHER
    assert classify([]) is ContactKind.OTHER
