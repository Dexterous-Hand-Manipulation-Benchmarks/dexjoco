"""Compares our proprioceptive state block with the 80-dim state of upstream's own evaluation runtime."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from dexjoco_bench.eval_protocol import EVALUATION_DIR
from dexjoco_bench.mujoco_sim import MujocoSimulation
from dexjoco_bench.state_layout import STATE_DIM, TCP_SLOT, tcp_start

STATE_SCRIPT = Path(__file__).parent / "upstream_state.py"
QUATERNION = slice(3, TCP_SLOT)  # within a TCP slot: position, then the quaternion w, x, y, z


def assert_state_block_equals_upstream_runtime(simulation: MujocoSimulation, seed: int) -> None:
    observation = simulation.reset(seed)
    spec = simulation.spec
    command = [sys.executable, str(STATE_SCRIPT), spec.task, spec.hand, str(seed), str(EVALUATION_DIR)]
    upstream = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    mask = np.asarray(upstream["mask"], dtype=bool)
    assert spec.observation.state_mask == tuple(mask)
    ours = np.zeros(STATE_DIM)
    ours[mask] = observation[spec.observation.slice_of("state")]
    theirs = np.asarray(upstream["state"], dtype=np.float64)
    rest = np.ones(STATE_DIM, dtype=bool)
    for side in range(len(spec.action.sides)):
        quaternion = slice(tcp_start(side) + QUATERNION.start, tcp_start(side) + QUATERNION.stop)
        # same rotation, sign chosen by us
        assert abs(np.dot(ours[quaternion], theirs[quaternion])) == pytest.approx(1.0, abs=1e-6)
        rest[quaternion] = False
    # upstream's float32 state against our float64 values
    assert np.allclose(ours[rest], theirs[rest], atol=1e-6)
