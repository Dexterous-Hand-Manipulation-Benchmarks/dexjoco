"""Prints state digests of a noisy-hold rollout as JSON. A subprocess; argv: task hand seed steps [source dir].

With a source dir the pristine upstream package found there is used instead of the installed, patched one. Only the
renderer is stubbed (upstream's constructor creates one eagerly), and on non-Linux systems the hard-coded libm name.
"""

import ctypes
import ctypes.util
import hashlib
import importlib
import json
import sys
from typing import Any

import numpy as np

task, hand, scene_seed, steps = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
if len(sys.argv) > 5:
    sys.path.insert(0, sys.argv[5])

UPSTREAM_LIBM = "libm.so.6"  # upstream/dexjoco-x/simulator/dexjoco/numerics.py:14 at 47f2c99
real_cdll: Any = ctypes.CDLL


def cdll(name: str | None, *args: Any, **kwargs: Any) -> Any:
    return real_cdll(ctypes.util.find_library("m") if name == UPSTREAM_LIBM else name, *args, **kwargs)


if sys.platform != "linux":
    ctypes.CDLL = cdll  # type: ignore[misc]

rendering: Any = importlib.import_module("dexjoco.sim.rendering")


def stub(self: Any, *args: Any, **kwargs: Any) -> None:
    return None


rendering.MujocoRenderer.__init__ = stub
rendering.MujocoRenderer.render = stub

environments: Any = importlib.import_module("dexjoco.benchmark6.environments")
env: Any = environments.make_env(task, hand, seed=scene_seed, pixels=False)


def digest(obs: dict[str, Any]) -> str:
    state = obs["state"]
    parts = [np.asarray(state[key]).tobytes() for key in sorted(state)]
    parts.append(np.asarray(env._data.qpos).tobytes())
    return hashlib.md5(b"".join(parts)).hexdigest()


ACTION_NOISE = (
    0.5  # fraction of the action bounds: moves the arm and hand, so the controller and contacts are exercised
)


obs, _ = env.reset(seed=scene_seed)
digests = [digest(obs)]
hold: dict[str, Any] = env.hold_action()
rng = np.random.default_rng(scene_seed)


def noisy(side: str) -> Any:
    ids = env._native_ctrl_ids[side]
    limits = env._model.actuator_ctrlrange[ids]
    pose = np.r_[env._translation_bound * np.ones(3), env._rotation_bound * np.ones(3)]
    value = hold[side].copy()
    value[:6] += ACTION_NOISE * pose * rng.uniform(-1, 1, 6)
    spread = limits[:, 1] - limits[:, 0]
    value[6:] = np.clip(value[6:] + ACTION_NOISE * spread * rng.uniform(-1, 1, len(ids)), limits[:, 0], limits[:, 1])
    return value


for _ in range(steps):
    action = {side: noisy(side) for side in hold}
    obs, _, _, _, _ = env.step(action if len(action) > 1 else action["right"])
    digests.append(digest(obs))
print(json.dumps({"upstream": importlib.import_module("dexjoco").__file__, "digests": digests}))
