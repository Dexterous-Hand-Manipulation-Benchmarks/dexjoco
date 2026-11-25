"""Runs a pool as a method would, in an interpreter that has numpy and torch but maybe not mujoco.

Usage: client_script.py <fake|upstream> <worker python>. Prints what the client process loaded, as JSON.
"""

import json
import sys

import numpy as np
import torch

from dexjoco_bench.fake_sim import FakeFactory
from dexjoco_bench.pool import DexJocoVecEnv
from dexjoco_bench.simulation import INSPIRE, PICK_BUCKET, SimulationFactory, UpstreamFactory

STEPS = 3


def factory(kind: str) -> SimulationFactory:
    if kind == "fake":
        from helpers import fake_spec  # noqa: PLC0415  (tests/ is this script's directory)

        return FakeFactory(fake_spec())
    return UpstreamFactory(PICK_BUCKET, INSPIRE)


kind, worker_python = sys.argv[1], sys.argv[2]
env = DexJocoVecEnv(factory(kind), worker_python, num_envs=1, run_seed=0)
try:
    env.reset()
    for _ in range(STEPS):
        env.step(torch.zeros(1, env.action_dim))
finally:
    env.close()
print(
    json.dumps(
        {
            "mujoco_loaded": "mujoco" in sys.modules,
            "gymnasium_loaded": "gymnasium" in sys.modules,
            "numpy": np.__version__,
            "obs_dim": env.obs_dim,
        }
    )
)
