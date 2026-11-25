"""The patches change no physics: patched and pristine upstream (at the pinned commit) give the same states."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from dexjoco_bench.setup import UPSTREAM

pytestmark = pytest.mark.sim

DRIVER = Path(__file__).parent / "rollout_digests.py"
HAND = "inspire"
SCENE_SEED = 7
STEPS = 50


@pytest.fixture(scope="session")
def pristine_source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`simulator/` of the pinned commit without our patches, exported from git (it carries its meshes: ~350 MB)."""
    target = tmp_path_factory.mktemp("pristine_upstream")
    archive = subprocess.run(
        ["git", "-C", str(UPSTREAM), "archive", "HEAD", "simulator"], capture_output=True, check=True
    )
    subprocess.run(["tar", "-x", "-C", str(target)], input=archive.stdout, check=True)
    return target / "simulator"


def digests(task: str, source: Path | None) -> list[str]:
    command = [sys.executable, str(DRIVER), task, HAND, str(SCENE_SEED), str(STEPS)]
    if source is not None:
        command.append(str(source))
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return json.loads(output.splitlines()[-1])["digests"]


@pytest.mark.parametrize("task", ["pick_bucket", "bimanual_microwave_cook"])
def test_patched_rollout_equals_pristine_rollout(task: str, pristine_source: Path) -> None:
    patched = digests(task, None)
    assert len(set(patched)) > 1, "the rollout does not move the state, so the comparison proves nothing"
    assert patched == digests(task, pristine_source)
