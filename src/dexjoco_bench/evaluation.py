"""Evaluation with upstream's protocol: fixed test scenes, a deterministic policy, success = first native success.

Runs on the method side with a `DexJocoVecEnv`; each env plays one test episode at a time, so the result does not
depend on the number of envs.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from dexjoco_bench.eval_protocol import EvalScene
from dexjoco_bench.messages import EndCause
from dexjoco_bench.pool import DexJocoVecEnv
from dexjoco_bench.progress import (
    LOG_BUCKET_LIFT,
    LOG_FOOD_HEIGHT,
    LOG_FOOD_IN_BUCKET,
    LOG_HAND_FOOD_DISTANCE,
    EpisodeProgress,
)

# A deterministic policy on a batch: observations (n, obs_dim) to actions (n, action_dim) in [-1, 1]. Each row must
# be answered on its own (no state between calls), because the rows of a call are whichever episodes are running.
Policy = Callable[[torch.Tensor], torch.Tensor]


def constant_policy(action: NDArray[np.float32]) -> Policy:
    """The same action in every state, e.g. `home_action(spec.action)` for the floor policy."""
    constant = torch.as_tensor(action)
    return lambda observations: constant.expand(len(observations), -1)


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    scene: EvalScene  # upstream's policy seed is recorded for completeness; a deterministic policy does not use it
    success: bool
    steps: int
    time_to_success_s: float | None  # None unless the episode succeeded
    episode_return: float
    end_cause: EndCause
    progress: EpisodeProgress


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    task: str
    hand: str
    episodes: tuple[EpisodeResult, ...]  # in the order of the scenes

    @property
    def successes(self) -> int:
        return sum(episode.success for episode in self.episodes)

    @property
    def success_rate(self) -> float:
        return self.successes / len(self.episodes)

    @property
    def standard_error(self) -> float:
        """Binomial standard error of the success rate."""
        rate = self.success_rate
        return math.sqrt(rate * (1.0 - rate) / len(self.episodes))

    @property
    def diverged(self) -> int:
        """Episodes that ended because the simulation diverged; they count as failures."""
        return sum(episode.end_cause == EndCause.NAN for episode in self.episodes)

    @property
    def mean_time_to_success_s(self) -> float | None:
        times = [e.time_to_success_s for e in self.episodes if e.time_to_success_s is not None]
        return sum(times) / len(times) if times else None


def evaluate(env: DexJocoVecEnv, policy: Policy, scenes: Sequence[EvalScene]) -> EvaluationResult:
    """Play every scene once, each episode to its first success or the horizon."""
    if not scenes:
        raise ValueError("No scenes to evaluate.")
    waiting = list(reversed(range(len(scenes))))  # indices of the scenes not started yet, the next one last
    running: dict[int, int] = {}  # env -> index of the scene it plays
    returns = [0.0] * env.num_envs
    results: dict[int, EpisodeResult] = {}
    observations = env.reset()[0]

    def start_next(worker_id: int) -> None:
        if waiting:
            index = waiting.pop()
            running[worker_id] = index
            observations[worker_id] = torch.as_tensor(env.reset_env(worker_id, scenes[index].scene_seed))

    for worker_id in range(env.num_envs):
        start_next(worker_id)
    while running:
        active = list(running)
        actions = torch.zeros(env.num_envs, env.action_dim)
        with torch.no_grad():
            actions[active] = policy(observations[active])
        observations, reward, _, _, info = env.step(actions)
        for worker_id in active:
            returns[worker_id] += float(reward[worker_id])
            if info["_final_obs"][worker_id]:
                index = running.pop(worker_id)
                results[index] = _episode_result(env, scenes[index], returns[worker_id], info, worker_id)
                returns[worker_id] = 0.0
                start_next(worker_id)
    return EvaluationResult(env.spec.task, env.spec.hand, tuple(results[i] for i in range(len(scenes))))


def _episode_result(
    env: DexJocoVecEnv, scene: EvalScene, episode_return: float, info: dict[str, Any], i: int
) -> EpisodeResult:
    causes = info["end_cause"]
    cause = EndCause.SUCCESS if causes.success[i] else EndCause.NAN if causes.nan[i] else EndCause.HORIZON
    log = info["log"]
    steps = int(log["episode_length"][i])
    return EpisodeResult(
        scene=scene,
        success=cause == EndCause.SUCCESS,
        steps=steps,
        time_to_success_s=steps * env.spec.control_dt if cause == EndCause.SUCCESS else None,
        episode_return=episode_return,
        end_cause=cause,
        progress=EpisodeProgress(
            min_hand_food_distance=float(log[LOG_HAND_FOOD_DISTANCE][i]),
            max_food_height=float(log[LOG_FOOD_HEIGHT][i]),
            food_in_bucket=bool(log[LOG_FOOD_IN_BUCKET][i]),
            max_bucket_lift=float(log[LOG_BUCKET_LIFT][i]),
        ),
    )
