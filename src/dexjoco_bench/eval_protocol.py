"""Upstream's evaluation protocol, read from its `eval_protocol.json`. Stdlib only."""

import json
from dataclasses import dataclass
from typing import Any

from dexjoco_bench.setup import UPSTREAM

EVALUATION_DIR = UPSTREAM / "evaluation"
PROTOCOL_FILE = EVALUATION_DIR / "eval_protocol.json"


def load_protocol() -> dict[str, Any]:
    return json.loads(PROTOCOL_FILE.read_text())


@dataclass(frozen=True, slots=True)
class EvalScene:
    """One official test episode: the scene it starts in and the seed upstream gives the policy for it."""

    scene_seed: int
    policy_seed: int


def eval_scenes(task: str) -> tuple[EvalScene, ...]:
    """The 150 test episodes of a task, in upstream's order (evaluation/evaluate.py:55-56)."""
    protocol = load_protocol()
    if task not in protocol["test_scene_seeds"]:
        raise ValueError(f"{PROTOCOL_FILE} has no test scenes for task {task!r}; it has {sorted(protocol['tasks'])}.")
    scene_seeds: list[int] = protocol["test_scene_seeds"][task]
    policy_seeds: list[int] = protocol["policy_seeds"][task]
    return tuple(EvalScene(scene, policy) for scene, policy in zip(scene_seeds, policy_seeds, strict=True))
