"""The version record: a clean checkout with the patched simulator reports no problem; anything else is named."""

import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from dexjoco_bench import setup
from dexjoco_bench.version import CheckoutState, checkout_state

SUBMODULE = "upstream/dexjoco-x"
ORIGINAL = "one\ntwo\n"
PATCH = """\
--- a/file.txt
+++ b/file.txt
@@ -1,2 +1,2 @@
 one
-two
+three
"""


def git(directory: Path, *arguments: str) -> None:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "protocol.file.allow=always"]
    subprocess.run([*command, "-C", str(directory), *arguments], check=True, capture_output=True)


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository with a simulator submodule that has our patch applied, as `dexjoco-bench-setup` leaves it."""
    simulator_origin = tmp_path / "origin"
    simulator_origin.mkdir()
    (simulator_origin / "file.txt").write_text(ORIGINAL)
    git(simulator_origin, "init", "-q")
    git(simulator_origin, "add", ".")
    git(simulator_origin, "commit", "-q", "-m", "simulator")
    root = tmp_path / "repo"
    (root / "patches").mkdir(parents=True)
    (root / "patches" / "0001-change.patch").write_text(PATCH)
    git(root, "init", "-q")
    git(root, "submodule", "add", "-q", str(simulator_origin), SUBMODULE)
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "repo")
    monkeypatch.setattr(setup, "REPO_ROOT", root)
    monkeypatch.setattr(setup, "UPSTREAM", root / SUBMODULE)
    monkeypatch.setattr(setup, "PATCH_DIR", root / "patches")
    setup.apply_patch(root / "patches" / "0001-change.patch")
    return root


def test_a_clean_checkout_with_the_patched_simulator_has_no_problem(checkout: Path) -> None:
    state = checkout_state()
    assert state.problems() == []
    assert state.simulator_head == state.simulator_pinned and len(state.head) == 40


def test_the_modified_simulator_is_not_an_uncommitted_change_of_the_repository(checkout: Path) -> None:
    assert checkout_state().uncommitted == ()


def test_an_uncommitted_file_in_the_repository_is_a_problem(checkout: Path) -> None:
    (checkout / "notes.txt").write_text("x")
    assert checkout_state().problems() == ["uncommitted change: ?? notes.txt"]


def test_a_missing_patch_is_a_problem(checkout: Path) -> None:
    git(checkout / SUBMODULE, "checkout", "--", ".")
    assert "not exactly the pinned commit plus patches/" in checkout_state().problems()[0]


def test_an_extra_edit_of_the_simulator_is_a_problem(checkout: Path) -> None:
    (checkout / SUBMODULE / "file.txt").write_text("one\nthree\nfour\n")
    assert "not exactly the pinned commit plus patches/" in checkout_state().problems()[0]


def test_an_extra_file_in_the_simulator_is_a_problem(checkout: Path) -> None:
    (checkout / SUBMODULE / "stray.txt").write_text("x")
    assert "not exactly the pinned commit plus patches/" in checkout_state().problems()[0]


def test_a_simulator_commit_other_than_the_pinned_one_is_a_problem(checkout: Path) -> None:
    git(checkout / SUBMODULE, "stash", "-q")
    (checkout / SUBMODULE / "other.txt").write_text("x")
    git(checkout / SUBMODULE, "add", ".")
    git(checkout / SUBMODULE, "commit", "-q", "-m", "other")
    git(checkout / SUBMODULE, "stash", "pop", "-q")
    assert any("but the repository pins" in problem for problem in checkout_state().problems())


def test_the_state_survives_the_json_a_worker_environment_prints(checkout: Path) -> None:
    state = checkout_state()
    assert CheckoutState.from_json(json.dumps(asdict(state))) == state


def test_an_uninitialised_simulator_submodule_fails_loudly(checkout: Path) -> None:
    shutil.rmtree(checkout / SUBMODULE)
    (checkout / SUBMODULE).mkdir()
    with pytest.raises(RuntimeError, match="not a git checkout.*submodule update --init"):
        checkout_state()
