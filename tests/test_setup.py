import subprocess
from pathlib import Path

import pytest

from dexjoco_bench import setup

PATCH = """\
--- a/file.txt
+++ b/file.txt
@@ -1 +1 @@
-old
+new
"""


@pytest.fixture
def upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    repo = tmp_path / "upstream"
    repo.mkdir()
    (repo / "file.txt").write_text("old\n")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    monkeypatch.setattr(setup, "UPSTREAM", repo)
    return repo


def test_apply_patch_is_idempotent(upstream: Path, tmp_path: Path) -> None:
    patch = tmp_path / "0001-change.patch"
    patch.write_text(PATCH)
    setup.apply_patch(patch)
    setup.apply_patch(patch)
    assert (upstream / "file.txt").read_text() == "new\n"


def test_apply_patch_fails_loudly_when_tree_differs(upstream: Path, tmp_path: Path) -> None:
    (upstream / "file.txt").write_text("edited by hand\n")
    patch = tmp_path / "0001-change.patch"
    patch.write_text(PATCH)
    with pytest.raises(RuntimeError, match="(?s)git submodule update.*git said: error: patch failed"):
        setup.apply_patch(patch)
