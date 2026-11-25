"""Upstream's evaluation protocol, read from its `eval_protocol.json`. Stdlib only."""

import json
from dataclasses import dataclass

from dexjoco_bench.setup import UPSTREAM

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
