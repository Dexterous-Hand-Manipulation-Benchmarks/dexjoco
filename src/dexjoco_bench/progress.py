"""Progress measures of the pick bucket task, so that runs without any success can still be told apart.

Stdlib only: the samples are made in the worker's simulation and travel to the method side as plain floats.
"""

import math
from dataclasses import dataclass

# Keys of the per-episode progress in `info["log"]`, one source of truth for the pool, the tests and the scripts.
LOG_HAND_FOOD_DISTANCE = "min_hand_food_distance"
LOG_FOOD_HEIGHT = "max_food_height"
LOG_FOOD_IN_BUCKET = "food_in_bucket"
LOG_BUCKET_LIFT = "max_bucket_lift"
PROGRESS_LOG_KEYS = (LOG_HAND_FOOD_DISTANCE, LOG_FOOD_HEIGHT, LOG_FOOD_IN_BUCKET, LOG_BUCKET_LIFT)


@dataclass(frozen=True, slots=True)
class ProgressSample:
    """The task state after one step, in metres."""

    hand_food_distance: float  # from the tool centre point of the hand to the food
    food_height: float  # world z of the food
    food_in_bucket: bool  # upstream's `inside` test of its success predicate
    bucket_lift: float  # smallest rise of the bucket's bottom sites since reset: upstream's success needs >= 0.15


@dataclass(frozen=True, slots=True)
class EpisodeProgress:
    """The best value of each measure over one episode; NaN where the episode had no step."""

    min_hand_food_distance: float
    max_food_height: float
    food_in_bucket: bool  # true if the food was in the bucket at any step
    max_bucket_lift: float

    def as_log(self) -> dict[str, float]:
        return {
            LOG_HAND_FOOD_DISTANCE: self.min_hand_food_distance,
            LOG_FOOD_HEIGHT: self.max_food_height,
            LOG_FOOD_IN_BUCKET: float(self.food_in_bucket),
            LOG_BUCKET_LIFT: self.max_bucket_lift,
        }


class ProgressTracker:
    """Accumulates the samples of one episode."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._samples: list[ProgressSample] = []

    def update(self, sample: ProgressSample) -> None:
        self._samples.append(sample)

    def summary(self) -> EpisodeProgress:
        if not self._samples:
            return EpisodeProgress(math.nan, math.nan, False, math.nan)
        return EpisodeProgress(
            min_hand_food_distance=min(s.hand_food_distance for s in self._samples),
            max_food_height=max(s.food_height for s in self._samples),
            food_in_bucket=any(s.food_in_bucket for s in self._samples),
            max_bucket_lift=max(s.bucket_lift for s in self._samples),
        )
