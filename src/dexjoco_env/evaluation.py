"""Evaluation with upstream's protocol: fixed test scenes, a deterministic policy, success = first native success.

Runs on the method side with a `DexJocoVecEnv`; each env plays one test episode at a time, so the result does not
depend on the number of envs.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from dexjoco_env.eval_protocol import EvalScene
from dexjoco_env.messages import EndCause
from dexjoco_env.pool import DexJocoVecEnv, EndCauses
from dexjoco_env.spec import TaskSpec

# z of the two-sided 95 % normal interval
Z_95 = 1.959964

# A policy on a batch: observations (n, obs_dim) and the scene each row plays to actions (n, action_dim) in [-1, 1].
# The rows of a call are whichever episodes are running, so a row must be answered from its own observation and
# scene only (a stochastic policy keeps one random stream per scene). A policy that normalises observations uses
# statistics frozen for the evaluation, not the running ones of training. A deterministic policy ignores the scenes.
Policy = Callable[[torch.Tensor, Sequence[EvalScene]], torch.Tensor]


def constant_policy(action: NDArray[np.float32]) -> Policy:
    """The same action in every state, e.g. `home_action(spec.action)` for the floor policy."""
    constant = torch.as_tensor(action)
    return lambda observations, scenes: constant.expand(len(observations), -1)


def uniform_random_policy(action_dim: int) -> Policy:
    """Every action dimension uniform in [-1, 1], from one generator per scene seeded with upstream's policy seed.

    The second floor next to the constant home policy: it moves the arm and the hand, so spurious successes of a
    moving policy show up. Each scene has its own stream, so the result does not depend on the number of envs.
    Scenes must be distinct, and a policy is made fresh for each evaluation (the streams keep running).
    """
    generators: dict[int, torch.Generator] = {}

    def policy(observations: torch.Tensor, scenes: Sequence[EvalScene]) -> torch.Tensor:
        for scene in scenes:
            if scene.scene_seed not in generators:
                generators[scene.scene_seed] = torch.Generator().manual_seed(scene.policy_seed)
        rows = [2.0 * torch.rand(action_dim, generator=generators[scene.scene_seed]) - 1.0 for scene in scenes]
        return torch.stack(rows)

    return policy


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    scene: EvalScene  # upstream's policy seed is recorded for completeness; a deterministic policy does not use it
    success: bool
    steps: int
    time_to_success_s: float | None  # None unless the episode succeeded
    episode_return: float
    end_cause: EndCause
    progress: dict[str, float]  # by measure name, as in `info["log"]`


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
    def success_interval(self) -> tuple[float, float]:
        """Wilson 95 % interval of the success rate: the evaluation noise of this one checkpoint on these scenes.

        Unlike the standard error it is not zero at 0 or all successes (0 of 150 still allows about 2.5 %). It says
        nothing about the variation between training seeds.
        """
        n = len(self.episodes)
        rate = self.success_rate
        scale = 1.0 + Z_95**2 / n
        centre = (rate + Z_95**2 / (2 * n)) / scale
        half_width = Z_95 * math.sqrt(rate * (1.0 - rate) / n + Z_95**2 / (4 * n**2)) / scale
        return centre - half_width, centre + half_width

    @property
    def diverged(self) -> int:
        """Episodes that ended because the simulation diverged; they count as failures."""
        return sum(episode.end_cause == EndCause.NAN for episode in self.episodes)

    @property
    def mean_time_to_success_s(self) -> float | None:
        """Mean over the successful episodes only, so a method that succeeds rarely but fast looks fast."""
        times = [e.time_to_success_s for e in self.episodes if e.time_to_success_s is not None]
        return sum(times) / len(times) if times else None


def evaluate(env: DexJocoVecEnv, policy: Policy, scenes: Sequence[EvalScene]) -> EvaluationResult:
    """Play every scene once, each episode to its first success or the horizon.

    Pass an env of its own, not the training env: this resets every env (cutting running training episodes), and
    when an episode ends the env's autoreset draws the next scene from its training seed sequence. Envs that have no
    scene left are stepped with zero actions until the last episode ends. The policy must be deterministic with a
    frozen observation normaliser.
    """
    return _play(env, policy, scenes, poses=None)


def evaluate_with_poses(
    env: DexJocoVecEnv, policy: Policy, scenes: Sequence[EvalScene]
) -> tuple[EvaluationResult, tuple[NDArray[np.float32], ...]]:
    """`evaluate` on a pool that records poses, and per scene the poses of its episode (rows, pose dim).

    The first row is the reset pose, then one row follows per finite step; the last one is the final state. Save them
    with `pose_file.save_poses`.
    """
    if not env.record_poses:
        raise ValueError("The pool does not record poses. Create it with record_poses=True, or use evaluate().")
    poses: list[list[NDArray[np.float32]]] = [[] for _ in scenes]
    result = _play(env, policy, scenes, poses)
    return result, tuple(np.stack(rows) for rows in poses)


def _play(
    env: DexJocoVecEnv, policy: Policy, scenes: Sequence[EvalScene], poses: list[list[NDArray[np.float32]]] | None
) -> EvaluationResult:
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
            if poses is not None:
                poses[index].append(env.poses[worker_id])

    for worker_id in range(env.num_envs):
        start_next(worker_id)
    while running:
        active = list(running)
        actions = torch.zeros(env.num_envs, env.action_dim, device=env.device)
        with torch.no_grad():
            actions[active] = policy(observations[active], [scenes[running[worker_id]] for worker_id in active])
        observations, reward, _, _, info = env.step(actions)
        causes: EndCauses = info["end_cause"]
        log: dict[str, torch.Tensor] = info["log"]
        for worker_id in active:
            returns[worker_id] += float(reward[worker_id])
            if poses is not None and not causes.nan[worker_id]:  # a diverged step has no pose
                poses[running[worker_id]].append(env.poses[worker_id])
            if info["_final_obs"][worker_id]:
                index = running.pop(worker_id)
                results[index] = _episode_result(env.spec, scenes[index], returns[worker_id], causes, log, worker_id)
                returns[worker_id] = 0.0
                start_next(worker_id)
    return EvaluationResult(env.spec.task, env.spec.hand, tuple(results[i] for i in range(len(scenes))))


def _episode_result(
    spec: TaskSpec,
    scene: EvalScene,
    episode_return: float,
    causes: EndCauses,
    log: dict[str, torch.Tensor],
    worker_id: int,
) -> EpisodeResult:
    cause = (
        EndCause.SUCCESS if causes.success[worker_id] else EndCause.NAN if causes.nan[worker_id] else EndCause.HORIZON
    )
    steps = int(log["episode_length"][worker_id])
    return EpisodeResult(
        scene=scene,
        success=cause == EndCause.SUCCESS,
        steps=steps,
        time_to_success_s=steps * spec.control_dt if cause == EndCause.SUCCESS else None,
        episode_return=episode_return,
        end_cause=cause,
        progress={measure.name: float(log[measure.name][worker_id]) for measure in spec.progress},
    )
