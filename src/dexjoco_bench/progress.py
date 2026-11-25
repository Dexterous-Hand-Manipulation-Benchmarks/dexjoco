"""Progress measures, so that runs without any success can still be told apart.

Stdlib only: the samples are made in the worker's simulation and travel to the method side as plain floats. Which
measures a task has is part of its `TaskSpec` (`spec.progress`); a flag is a measure that is 0 or 1 and aggregated by
its maximum ("at any step").
"""

import math
from collections.abc import Sequence

from dexjoco_bench.spec import Aggregate, ProgressMeasure

# One value per measure after one step, in the order of `spec.progress`.
ProgressSample = tuple[float, ...]
# The aggregate of one episode, one value per measure in the order of `spec.progress`. Names appear only where the
# values are logged (`info["log"]`) and reported (`EpisodeResult.progress`).
EpisodeProgress = tuple[float, ...]


def no_progress(measures: Sequence[ProgressMeasure]) -> EpisodeProgress:
    """NaN for every measure: no episode ended, or the episode had no step."""
    return (math.nan,) * len(measures)


_BETTER = {Aggregate.MIN: min, Aggregate.MAX: max}


class ProgressTracker:
    """The running aggregate of one episode's samples."""

    def __init__(self, measures: Sequence[ProgressMeasure]) -> None:
        self._measures = tuple(measures)
        self.reset()

    def reset(self) -> None:
        self._best: EpisodeProgress | None = None

    def update(self, sample: ProgressSample) -> None:
        if len(sample) != len(self._measures):
            raise ValueError(
                f"A progress sample has {len(sample)} values; the task has {len(self._measures)} measures."
            )
        if self._best is None:
            self._best = sample
            return
        self._best = tuple(
            _BETTER[measure.aggregate](kept, new)
            for measure, kept, new in zip(self._measures, self._best, sample, strict=True)
        )

    def summary(self) -> EpisodeProgress:
        return no_progress(self._measures) if self._best is None else self._best
