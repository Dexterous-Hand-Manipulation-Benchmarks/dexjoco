"""The pick bucket potential reads the task's own progress measures and orders its stages."""

import numpy as np
import torch
from numpy.typing import NDArray

from dexjoco_env import staged_reward
from dexjoco_env.upstream_tasks import BUCKET_MEASURES, OPPOSING_FINGERS, ContactKind, HandPart, classify

FAR = 1.0


def potential(distance: float, contact: float, rise_in_hand: float, grasp: float = 0.0) -> float:
    progress = {measure.name: torch.tensor([0.0]) for measure in BUCKET_MEASURES}
    progress["min_wrist_food_distance"] = torch.tensor([distance])
    progress["hand_food_contact"] = torch.tensor([contact])
    progress["hand_food_grasp"] = torch.tensor([grasp])
    progress["max_food_rise_in_hand"] = torch.tensor([rise_in_hand])
    return float(staged_reward.bucket_potential(progress)[0])


def touching(*parts: HandPart) -> NDArray[np.bool_]:
    flags = np.zeros(len(HandPart), dtype=bool)
    flags[list(parts)] = True
    return flags


def test_the_potential_reads_only_the_bucket_measures() -> None:
    progress = {measure.name: torch.zeros(2) for measure in BUCKET_MEASURES}
    assert staged_reward.bucket_potential(progress).shape == (2,)


def test_stages_rise_from_far_to_reached_to_touched_to_grasped_to_lifted() -> None:
    reach = staged_reward.WRIST_FOOD_DISTANCE_FLOOR
    far = potential(FAR, 0.0, 0.0)
    reached = potential(reach, 0.0, 0.0)
    touched = potential(reach, 1.0, 0.0)
    grasped = potential(reach, 1.0, 0.0, grasp=1.0)
    lifted = potential(reach, 1.0, staged_reward.FOOD_RISE_IN_HAND_FULL, grasp=1.0)
    assert (far, reached, touched, grasped, lifted) == (
        0.0,
        staged_reward.REACH_TOP,
        staged_reward.CONTACT_LEVEL,
        staged_reward.GRASP_LEVEL,
        staged_reward.GRASP_LEVEL + staged_reward.LIFT_SPAN,
    )


def test_a_rise_without_a_grasp_pays_no_more_than_a_touch() -> None:
    held_by_the_palm = potential(staged_reward.WRIST_FOOD_DISTANCE_FLOOR, 1.0, staged_reward.FOOD_RISE_IN_HAND_FULL)
    assert held_by_the_palm == staged_reward.CONTACT_LEVEL


def test_the_lift_ramp_starts_at_the_grasp_level() -> None:
    reach = staged_reward.WRIST_FOOD_DISTANCE_FLOOR
    half = staged_reward.FOOD_RISE_IN_HAND_FULL / 2
    assert potential(reach, 1.0, half, grasp=1.0) == staged_reward.GRASP_LEVEL + staged_reward.LIFT_SPAN / 2


def test_the_thumb_with_any_opposing_finger_is_a_grasp() -> None:
    for finger in OPPOSING_FINGERS:
        assert classify(touching(HandPart.THUMB, finger)) is ContactKind.GRASP


def test_the_palm_or_the_fingers_alone_or_the_thumb_alone_are_no_grasp() -> None:
    assert classify(touching(HandPart.PALM)) is ContactKind.PALM_ONLY
    assert classify(touching(HandPart.INDEX, HandPart.MIDDLE)) is ContactKind.FINGERS_WITHOUT_THUMB
    assert classify(touching(HandPart.PALM, HandPart.THUMB)) is ContactKind.OTHER
    assert classify(touching()) is ContactKind.OTHER
