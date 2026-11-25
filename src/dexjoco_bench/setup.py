"""Apply our patch set to the pinned DexJoCo-X submodule (`uv run dexjoco-bench-setup`)."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = REPO_ROOT / "upstream" / "dexjoco-x"
PATCH_DIR = REPO_ROOT / "patches"


def _git_apply(patch: Path, *flags: str) -> bool:
    command = ["git", "-C", str(UPSTREAM), "apply", *flags, str(patch)]
    return subprocess.run(command, capture_output=True, check=False).returncode == 0


def is_applied(patch: Path) -> bool:
    return _git_apply(patch, "--reverse", "--check")


def apply_patch(patch: Path) -> None:
    """Apply `patch` to the submodule work tree; do nothing if it is already applied."""
    if is_applied(patch):
        return
    if not _git_apply(patch, "--check"):
        raise RuntimeError(
            f"{patch.name} neither applies to nor is already part of {UPSTREAM}. "
            "The submodule is probably not at the pinned commit or was edited by hand: run "
            "`git submodule update --init` and `git -C upstream/dexjoco-x checkout -- .`, "
            "then run this setup again."
        )
    if not _git_apply(patch):
        raise RuntimeError(f"git apply failed for {patch.name} although --check passed.")


def patches() -> list[Path]:
    return sorted(PATCH_DIR.glob("[0-9][0-9][0-9][0-9]-*.patch"))


def main() -> None:
    if not (UPSTREAM / "simulator").is_dir():
        sys.exit("upstream/dexjoco-x is empty: run `git submodule update --init` first.")
    for patch in patches():
        apply_patch(patch)
        print(f"applied {patch.name}")


if __name__ == "__main__":
    main()
