"""Staged potentials over a task's progress measures, for the reward layer `vecenv_contract.shaping.PotentialShaping`.

The simulation never sees them: the env reports its progress measures every step, and the layer turns them into a
shaped reward, the same for every method. A potential is the highest stage reached in the current state; each stage's
band starts above the previous band's ceiling, so the potential rises with every stage even where an earlier measure
falls. The measures are this step's readings (the `max_` in their
names belongs to the per-episode aggregate), so the potential is a function of the current state.
"""

from collections.abc import Callable, Mapping

import torch

from dexjoco_env.simulation import PICK_BUCKET

# Pick bucket: reach the food, touch it, lift it. No stage for food in the bucket yet: upstream's in-bucket test (an
# axis-aligned box around the yawed bucket) also fires with the food untouched on the table, so a stage on it would pay
# for nothing. Distances and heights in metres, from per-step samples of the 50 upstream Inspire demos and 400
# random-action episodes.
# The wrist flange stays about a hand's length from the food while the fingers hold it: the demos bottom out here.
WRIST_FOOD_DISTANCE_FLOOR = 0.18
WRIST_FOOD_DISTANCE_SPAN = 0.30  # the reach stage starts paying at floor + span
# The lift stage pays nothing above the contact level below this rise. In 400 random-action episodes the ones that
# touched the food reached at most 1.95 cm of rise in hand (median 0.68 cm), and policies trained 3M steps on this
# reward held about 1.0-1.1 cm while touching: below 2 cm the stage would pay for jostling the food, not lifting it.
# The demos lift about 29 cm.
FOOD_RISE_IN_HAND_MIN = 0.02
# The lift stage pays in full from here: below the lowest height (0.162) at which a demo hand lets go over the bucket.
FOOD_RISE_IN_HAND_FULL = 0.15
REACH_TOP = 1.0
CONTACT_LEVEL = 2.0
LIFT_SPAN = 3.0
# Twice the highest potential, so a success is worth more than holding the food up until the time limit.
SUCCESS_SCALE = 2 * (CONTACT_LEVEL + LIFT_SPAN)


def _ramp(values: torch.Tensor, full: float) -> torch.Tensor:
    return (values / full).clamp(0.0, 1.0)


def bucket_potential(progress: Mapping[str, torch.Tensor]) -> torch.Tensor:
    reach = 1.0 - _ramp(progress["min_wrist_food_distance"] - WRIST_FOOD_DISTANCE_FLOOR, WRIST_FOOD_DISTANCE_SPAN)
    lift_ramp = _ramp(
        progress["max_food_rise_in_hand"] - FOOD_RISE_IN_HAND_MIN, FOOD_RISE_IN_HAND_FULL - FOOD_RISE_IN_HAND_MIN
    )
    lift = progress["hand_food_contact"] * (CONTACT_LEVEL + LIFT_SPAN * lift_ramp)
    return torch.maximum(REACH_TOP * reach, lift)


STAGED_POTENTIALS: Mapping[str, Callable[[Mapping[str, torch.Tensor]], torch.Tensor]] = {PICK_BUCKET: bucket_potential}
