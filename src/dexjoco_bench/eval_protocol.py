"""Upstream's evaluation protocol, read from its `eval_protocol.json`. Stdlib only."""

import json
from dataclasses import dataclass

from dexjoco_bench.setup import UPSTREAM

# Scene seeds for model selection during training, between upstream's test seeds (10,000,000+) and smoke seeds
# (20,000,000+) below and the training seeds (100,000,000+) above; each task has its own block.
VALIDATION_SEED_START = 30_000_000
VALIDATION_SEEDS_PER_TASK = 1_000
# smoke.py seeds a run as base + 100 * task index + hand index.
SMOKE_SEEDS_PER_TASK = 100
EVALUATION_DIR = UPSTREAM / "evaluation"
PROTOCOL_FILE = EVALUATION_DIR / "eval_protocol.json"


@dataclass(frozen=True, slots=True)
class EvalProtocol:
    """The fields of `eval_protocol.json` that we read; the task names in `tasks` are those of the two seed maps."""

    tasks: tuple[str, ...]
    smoke_seed_base: int
    test_scene_seeds: dict[str, tuple[int, ...]]
    policy_seeds: dict[str, tuple[int, ...]]


def load_protocol() -> EvalProtocol:
    raw = json.loads(PROTOCOL_FILE.read_text())
    return EvalProtocol(
        tasks=tuple(raw["tasks"]),
        smoke_seed_base=int(raw["smoke_seed_base"]),
        test_scene_seeds={task: tuple(seeds) for task, seeds in raw["test_scene_seeds"].items()},
        policy_seeds={task: tuple(seeds) for task, seeds in raw["policy_seeds"].items()},
    )


@dataclass(frozen=True, slots=True)
class EvalScene:
    """One official test episode: the scene it starts in and the seed upstream gives the policy for it."""

    scene_seed: int
    policy_seed: int


def eval_scenes(task: str) -> tuple[EvalScene, ...]:
    """The 150 test episodes of a task, in upstream's order (evaluation/evaluate.py:55-56)."""
    protocol = load_protocol()
    if task not in protocol.test_scene_seeds:
        raise ValueError(f"{PROTOCOL_FILE} has no test scenes for task {task!r}; it has {sorted(protocol.tasks)}.")
    pairs = zip(protocol.test_scene_seeds[task], protocol.policy_seeds[task], strict=True)
    return tuple(EvalScene(scene, policy) for scene, policy in pairs)


def validation_scenes(task: str, count: int) -> tuple[EvalScene, ...]:
    """The first `count` validation scenes of a task: fixed seeds that are no test, smoke, demo or training scene.

    For evaluations during training whose curves are used to choose settings; the test scenes are for the final one.
    The policy seed is the scene seed (upstream gives none for scenes it did not define).
    """
    tasks = load_protocol().tasks
    if task not in tasks:
        raise ValueError(f"{PROTOCOL_FILE} has no task {task!r}; it has {sorted(tasks)}.")
    if not 0 < count <= VALIDATION_SEEDS_PER_TASK:
        raise ValueError(f"{count} validation scenes asked for; there are 1 to {VALIDATION_SEEDS_PER_TASK} per task.")
    start = VALIDATION_SEED_START + tasks.index(task) * VALIDATION_SEEDS_PER_TASK
    return tuple(EvalScene(seed, seed) for seed in range(start, start + count))


def validation_seed_range() -> tuple[int, int]:
    """Half-open range of all validation seeds of all tasks."""
    return VALIDATION_SEED_START, VALIDATION_SEED_START + len(load_protocol().tasks) * VALIDATION_SEEDS_PER_TASK
