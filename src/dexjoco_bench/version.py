"""Which code a run used: the commit of this repository, the simulator's commit, and what is not committed. Stdlib only.

`python -m dexjoco_bench.version` prints the state as JSON, so a method can ask the interpreter that runs the workers.
"""

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from dexjoco_bench import setup


@dataclass(frozen=True, slots=True)
class CheckoutState:
    head: str  # commit of this repository
    simulator_head: str  # commit checked out in the simulator submodule
    simulator_pinned: str  # commit this repository pins the submodule to
    # `git status --porcelain` lines of this repository outside the submodule: uncommitted or untracked changes.
    uncommitted: tuple[str, ...]
    # The submodule's working tree differs from its commit by exactly our patches (`patches/`): all of them applied
    # and no other change. `dexjoco-bench-setup` leaves the submodule in this state, so it is always "modified".
    simulator_has_exactly_our_patches: bool

    @classmethod
    def from_json(cls, text: str) -> "CheckoutState":
        """The state as printed by `python -m dexjoco_bench.version`."""
        raw = json.loads(text)
        return cls(
            head=str(raw["head"]),
            simulator_head=str(raw["simulator_head"]),
            simulator_pinned=str(raw["simulator_pinned"]),
            uncommitted=tuple(str(line) for line in raw["uncommitted"]),
            simulator_has_exactly_our_patches=bool(raw["simulator_has_exactly_our_patches"]),
        )

    def problems(self) -> list[str]:
        """What makes the code of this run not follow from the commit alone; empty when it does."""
        found = [f"uncommitted change: {line}" for line in self.uncommitted]
        if self.simulator_head != self.simulator_pinned:
            found.append(
                f"simulator at {self.simulator_head[:12]} but the repository pins {self.simulator_pinned[:12]}"
            )
        if not self.simulator_has_exactly_our_patches:
            found.append(
                "the simulator's working tree is not exactly the pinned commit plus patches/ (run dexjoco-bench-setup)"
            )
        return found


def _git(directory: Path, *arguments: str) -> str:
    result = subprocess.run(["git", "-C", str(directory), *arguments], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(arguments)} failed in {directory} ({result.stderr.strip()}). The run has to record which "
            "commit it used, so dexjoco_bench must be installed editable from its git checkout (with the simulator "
            "submodule initialised): `uv pip install -e <checkout>`."
        )
    return result.stdout.rstrip("\n")


def _changed_lines(numstat: str) -> dict[str, tuple[int, int]]:
    """Added and deleted lines per path of `--numstat` output, summed when a path is listed more than once."""
    changes: dict[str, tuple[int, int]] = {}
    for line in numstat.splitlines():
        added, deleted, path = line.split("\t")
        before = changes.get(path, (0, 0))
        changes[path] = (before[0] + int(added), before[1] + int(deleted))
    return changes


def checkout_state() -> CheckoutState:
    setup.require_simulator_checkout()
    root, simulator = setup.REPO_ROOT, setup.UPSTREAM
    submodule = simulator.relative_to(root).as_posix()
    uncommitted = tuple(
        line for line in _git(root, "status", "--porcelain").splitlines() if line[3:].rstrip("/") != submodule
    )
    pinned = _git(root, "ls-tree", "HEAD", submodule).split()[2]
    patches = setup.patches()
    patch_numstats = "\n".join(_git(simulator, "apply", "--numstat", str(patch)) for patch in patches)
    exactly_ours = (
        all(setup.is_applied(patch) for patch in patches)
        and _changed_lines(_git(simulator, "diff", "--numstat")) == _changed_lines(patch_numstats)
        and not _git(simulator, "ls-files", "--others", "--exclude-standard")
    )
    return CheckoutState(
        head=_git(root, "rev-parse", "HEAD"),
        simulator_head=_git(simulator, "rev-parse", "HEAD"),
        simulator_pinned=pinned,
        uncommitted=uncommitted,
        simulator_has_exactly_our_patches=exactly_ours,
    )


def main() -> None:
    print(json.dumps(asdict(checkout_state())))


if __name__ == "__main__":
    main()
