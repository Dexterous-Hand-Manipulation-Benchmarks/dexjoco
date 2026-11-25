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
# The aggregate of one episode per measure name: the keys of the per-episode progress in `info["log"]`.
EpisodeProgress = dict[str, float]


def no_progress(measures: Sequence[ProgressMeasure]) -> EpisodeProgress:
    """NaN for every measure: no episode ended, or the episode had no step."""
    return dict.fromkeys((m.name for m in measures), math.nan)


class ProgressTracker:
    """Accumulates the samples of one episode."""

    def __init__(self, measures: Sequence[ProgressMeasure]) -> None:
        self._measures = tuple(measures)
        self.reset()

    def reset(self) -> None:
        self._samples: list[ProgressSample] = []

    def update(self, sample: ProgressSample) -> None:
        if len(sample) != len(self._measures):
            raise ValueError(
                f"A progress sample has {len(sample)} values; the task has {len(self._measures)} measures."
            )
        self._samples.append(sample)

    def summary(self) -> EpisodeProgress:
        if not self._samples:
            return no_progress(self._measures)
        best = {Aggregate.MIN: min, Aggregate.MAX: max}
        return {
            measure.name: best[measure.aggregate](sample[i] for sample in self._samples)
            for i, measure in enumerate(self._measures)
        }
