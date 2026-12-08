"""The pick bucket potential reads the task's own progress measures and orders its stages."""

import torch

from dexjoco_env import staged_reward
from dexjoco_env.upstream_tasks import BUCKET_MEASURES

FAR = 1.0


def potential(distance: float, contact: float, rise_in_hand: float) -> float:
    progress = {measure.name: torch.tensor([0.0]) for measure in BUCKET_MEASURES}
    progress["min_wrist_food_distance"] = torch.tensor([distance])
    progress["hand_food_contact"] = torch.tensor([contact])
    progress["max_food_rise_in_hand"] = torch.tensor([rise_in_hand])
    return float(staged_reward.bucket_potential(progress)[0])


def test_the_potential_reads_only_the_bucket_measures() -> None:
    progress = {measure.name: torch.zeros(2) for measure in BUCKET_MEASURES}
    assert staged_reward.bucket_potential(progress).shape == (2,)


def test_stages_rise_from_far_to_reached_to_touched_to_lifted() -> None:
    far = potential(FAR, 0.0, 0.0)
    reached = potential(staged_reward.WRIST_FOOD_DISTANCE_FLOOR, 0.0, 0.0)
    touched = potential(staged_reward.WRIST_FOOD_DISTANCE_FLOOR, 1.0, 0.0)
    lifted = potential(staged_reward.WRIST_FOOD_DISTANCE_FLOOR, 1.0, staged_reward.FOOD_RISE_IN_HAND_FULL)
    assert (far, reached, touched, lifted) == (
        0.0, staged_reward.REACH_TOP, staged_reward.CONTACT_LEVEL, staged_reward.CONTACT_LEVEL + staged_reward.LIFT_SPAN
    )  # fmt: skip
