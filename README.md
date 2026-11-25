# dexjoco-bench

Benchmark environment layer for [DexJoCo-X](https://github.com/dexjoco-x/DexJoCo-X-public), used to
compare reinforcement-learning methods on its tasks.

Upstream is a git submodule at `upstream/dexjoco-x`, pinned to commit `47f2c99`. We never copy or
modify upstream files in git history: our fixes are a patch set in `patches/` that
`dexjoco-bench-setup` applies to the submodule work tree (idempotent; it fails with instructions if a
patch neither applies nor is already applied). The patches make environments run headless, load libm
portably (macOS and Linux) and declare the observation space that the single-arm bucket task returns.
None changes physics or task logic.

## Setup

```
git clone --recurse-submodules <this repo>
uv sync
uv run dexjoco-bench-setup
```

Python 3.10 and the authors' pins (`mujoco==3.4.0`, `gymnasium==1.0.0`, `numpy==1.26.4`) are fixed in
`pyproject.toml`. `scipy` is capped below 1.15 because its wheels fail to load on macOS 27.

## Tests

```
uv run pytest -q          # includes the tests that build MuJoCo scenes (marker `sim`)
uv run pytest -q -m "not sim"
uv run ruff check && uv run basedpyright
```

## Licence

Our code is MIT (`LICENSE`), the same licence as upstream's code. Upstream's assets are not
redistributed here: some meshes are CC BY-NC-SA and some files have an unconfirmed licence (see
`upstream/dexjoco-x/LICENSE_STATUS.md`). Check upstream's licence files before reusing them.
