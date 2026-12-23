# dexjoco-env

Benchmark environment layer for [DexJoCo-X](https://github.com/dexjoco-x/DexJoCo-X-public), used to
compare reinforcement-learning methods on its tasks.

Upstream is a git submodule at `upstream/dexjoco-x`, pinned to commit `47f2c99`. We never copy or
modify upstream files in git history: our fixes are a patch set in `patches/` that
`dexjoco-env-setup` applies to the submodule work tree (idempotent; it fails with instructions if a
patch neither applies nor is already applied). The patches
- defer upstream's renderer until rendering is asked for, so the environments run headless. This covers the
  Inspire `pick_bucket` and `bimanual_microwave_cook` tasks; the other tasks (`hammer_nail`, `bimanual_photograph`,
  `bimanual_unlock_ipad`, `single_hand_hanoi`, and the Leap and Sharpa Wave bucket variants) still create the
  renderer in their constructor and are not yet patched,
- load libm portably (macOS and Linux) and fail if it is missing,
- declare the observation space that the single-arm bucket task returns.

None changes physics or task logic: a test compares 50 steps of the patched `pick_bucket` and
`bimanual_microwave_cook` environments with pristine upstream at the pinned commit.

## Setup

This repository is a submodule of the benchmark repo and depends on `packages/vecenv_contract` there, so install it
inside the benchmark checkout:

```
git clone https://github.com/Dexterous-Hand-Manipulation-Benchmarks/dexhand-bench
cd dexhand-bench
git submodule update --init --recursive environments/dexjoco
cd environments/dexjoco
uv sync --extra sim
uv run dexjoco-env-setup
```

Python 3.10 and the authors' pins (`mujoco==3.4.0`, `gymnasium==1.0.0`, `numpy==1.26.4`) are fixed in
`pyproject.toml`. `scipy` is capped below 1.15 because its wheels fail to load on macOS 27.

## Using it from a method

The method side depends on the shared vec-env contract package (`vecenv-contract`); outside the benchmark repo,
install it with
`pip install "git+https://github.com/Dexterous-Hand-Manipulation-Benchmarks/dexhand-bench#subdirectory=packages/vecenv_contract"`.

The simulator and the method run in different Python environments, because upstream pins `mujoco`,
`gymnasium` and `numpy` versions that the methods cannot share. The method imports only the client part
(numpy and torch, no mujoco, no gymnasium) and starts one worker process per env with the interpreter of
this repository's environment:

```python
from dexjoco_env.pool import DexJocoVecEnv
from dexjoco_env.simulation import UpstreamFactory

env = DexJocoVecEnv(
    UpstreamFactory("pick_bucket", "inspire"),
    python="<this repo>/.venv/bin/python",
    num_envs=16,
    run_seed=0,
    device="cuda",
)
obs, _ = env.reset()
obs, reward, terminated, truncated, info = env.step(actions)  # actions in [-1, 1], shape (16, env.action_dim)
```

Episodes autoreset inside `step`; `info["final_obs"]` is the last observation of an ended episode. The first
success is `terminated`, the horizon is `truncated` (the observation has no time), so a learner must
bootstrap truncated transitions from `final_obs`. `env.spec` holds the horizon, the discount, the action and
observation layouts and the seed ranges. Training scene seeds are derived from `run_seed`, the worker and the
episode counter, and never fall into upstream's test, smoke or demo seed ranges.

Adapter contract:
- Every `info["log"]` value (`nan`, `success`, `episode_length`, the progress) is NaN for the envs whose episode did
  not end in this step, so the mean over the ended episodes of a step is `nanmean`.
- A transition whose `info["log"]["nan"]` is 1 (the simulation diverged) is terminated with reward 0, and its
  `final_obs` is the last finite observation. Adapters keep it like any other terminal transition (one rule for all
  methods) and report the rate of NaN ends; dropping these transitions instead is an ablation for later.
- The discount is `env.spec.gamma`, defined once per task in `upstream_tasks.py` (0.997 for `pick_bucket`, 0.998 for
  `bimanual_microwave_cook`, whose demos are longer). Adapters read it from the spec and do not set their own (for a
  distributional critic, choose the return range from it).

Tasks with an observation layout: `pick_bucket` (right arm, observation 77) and `bimanual_microwave_cook` (both arms,
observation 108, action 24 = right then left, each side 6 TCP deltas and 6 hand targets); both with the Inspire hand.
In every per-side block the right side comes first. The privileged blocks hold the object state (the microwave task:
hot dog pose and velocity, door angle and velocity, the microwave's position, which varies with the table height).

## Evaluation and the floor check

`dexjoco_env.evaluation.evaluate(env, policy, scenes)` plays upstream's test scenes (`eval_scenes("pick_bucket")`:
150 scene seeds `10_000_000 + task index * 1000 + i` and policy seeds 17 to 166, read from upstream's
`eval_protocol.json`) with a deterministic policy, each episode to its first success or the horizon. The result holds
per-episode success, time to success, return and progress, and the success rate with its Wilson 95 % interval (the
evaluation noise of one checkpoint on these scenes; not the variation between training seeds).
`info["log"]` carries the same progress at the end of every training episode, under the names in `env.spec.progress`
(NaN where no episode ended). Pick bucket: `min_wrist_food_distance` (the wrist flange, not the fingertips),
`max_food_rise` (food z minus its z at reset, since the table height varies), `hand_food_contact` (flag: a hand geom
touches a food geom at any step; the hand is the Inspire hand, every geom below the body of upstream's
`attachment_site`, without the Panda arm's last link), `max_food_rise_in_hand` (the rise counted only at steps with such a contact), `food_in_bucket`, `max_bucket_lift`. Every measure is read after the physics step
like upstream's success test, so it lags the state by one substep (2 ms). Microwave: `max_door_angle` (rad), `hot_dog_inside` and `button_contact` (flags: at any step of the
episode), `min_hand_hotdog_distance` (the nearer wrist flange of the two sides to the hot dog), `hand_hotdog_contact`,
`max_hotdog_rise_in_hand` (rise since reset, counted only at steps where a hand touches the hot dog),
`min_hotdog_cavity_distance` (to the centre of the interior box; not zero inside it) and `hand_door_contact` (a hand
touches the door or its handle). The door is closed at reset in all 150 test scenes.

`uv run python scripts/floor_check.py --task bimanual_microwave_cook --scenes 5` plays two policies that do not solve
the task, the constant one that holds the home posture and a uniform-random one (one random stream per scene, seeded with
upstream's policy seed of that scene, so the result does not depend on the number of workers), and prints their rows next to each other. Neither may
succeed. The floor shows that nothing succeeds by accident; it does not show that a success is real (the success path
is tested by teleporting the food into a lifted bucket).

### Videos of evaluated episodes

`evaluate_with_poses(env, policy, scenes)` on a pool created with `record_poses=True` returns the same result as
`evaluate` and the poses of every episode (the reset pose, then one row per step up to the final state). Scores and
observations are the same with recording on or off. Save them with
`dexjoco_env.pose_file.save_poses(path, result, poses)` (about 0.2 MB per episode
of 1200 steps) and draw any episode later, in this repository's environment:

`MUJOCO_GL=egl uv run python scripts/render_episodes.py --poses poses.npz --out videos --scene-seed 10004000`

Poses only draw; they do not determine how the simulation continues. For that, `MujocoSimulation(task, hand,
save_states=True).state()` saves a state that `restore(scene_seed, state)` continues bitwise. It holds the simulation
state from before the step's last physics substep, because upstream reads body poses and contacts that belong to the
start of that substep; `mj_forward` on the restored fields would change them (then 37 to 42 of 50 replayed pick-bucket
demos still succeed instead of 50).

### Differences from upstream's evaluation

`evaluate` uses upstream's scenes and its success rule (the first native `succeed`), but it is not upstream's
evaluator (`upstream/dexjoco-x/evaluation/evaluate.py`), so a number from it is not a Table I number:
- Action chunks: upstream's policy plans 30 steps and executes 8 before it looks again; here the policy answers every
  step.
- Observation: upstream's policy sees the 80-dimensional proprioceptive state and camera images; here it sees the
  blocks of `env.spec.observation`, which include the object state (privileged) unless an adapter drops them.
- Policy seeds: upstream's policy seed drives the noise of a flow policy; a deterministic policy does not use it, so it
  is only recorded; the uniform-random floor seeds one stream per scene with it.
- Divergence: upstream aborts with an error when the final state is not finite, and does not notice that MuJoCo has
  silently reset a bad state; here such an episode ends as a NaN end, counts as a failure and is reported in
  `diverged`.
- Numerical environment: upstream refuses to produce formal results unless its numerical fingerprint (BLAS, libm,
  library versions) matches the reference; here the fingerprint is not checked, and the cluster's may differ.
- Repeats: upstream reports three repeats of 50 episodes; here the 150 scenes are one set.
- Progress: the progress measures are ours, read after the physics step like upstream's success test.

## Tests

```
uv run pytest -q          # includes the tests that build MuJoCo scenes (marker `sim`)
# one test needs a second interpreter with numpy and torch only: DEXJOCO_CLIENT_PYTHON=<path to its python>
uv run pytest -q -m "not sim"
uv run ruff check && uv run basedpyright
```

## Licence

Our code is MIT (`LICENSE`), the same licence as upstream's code. The files in `patches/` are modifications of
upstream's MIT-licensed code, so `LICENSE` also carries upstream's copyright line. Upstream's assets are not
redistributed here: some meshes are CC BY-NC-SA and some files have an unconfirmed licence (see
`upstream/dexjoco-x/LICENSE_STATUS.md`). Check upstream's licence files before reusing them.
