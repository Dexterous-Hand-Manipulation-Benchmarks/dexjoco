"""The pick bucket potential reads the task's own progress measures and orders its stages."""

import torch

from dexjoco_env import staged_reward
from dexjoco_env.upstream_tasks import BUCKET_MEASURES

FAR = 1.0


def potential(distance: float, contact: float, rise_in_hand: float, grasp: float = 0.0) -> float:
    progress = {measure.name: torch.tensor([0.0]) for measure in BUCKET_MEASURES}
    progress["min_wrist_food_distance"] = torch.tensor([distance])
    progress["hand_food_contact"] = torch.tensor([contact])
    progress["hand_food_grasp"] = torch.tensor([grasp])
    progress["max_food_rise_in_hand"] = torch.tensor([rise_in_hand])
    return float(staged_reward.bucket_potential(progress)[0])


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
