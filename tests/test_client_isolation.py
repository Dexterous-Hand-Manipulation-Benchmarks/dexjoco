"""The method side runs without mujoco and gymnasium; its workers run in the simulator's own environment."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CLIENT_PYTHON_VARIABLE = "DEXJOCO_CLIENT_PYTHON"


def run_client(client_python: str, kind: str) -> dict[str, object]:
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    command = [client_python, str(ROOT / "tests" / "client_script.py"), kind, sys.executable]
    result = subprocess.run(command, capture_output=True, text=True, check=True, env=environment, cwd=ROOT)
    return json.loads(result.stdout.splitlines()[-1])


def test_pool_with_the_fake_simulation_loads_neither_mujoco_nor_gymnasium() -> None:
    loaded = run_client(sys.executable, "fake")
    assert loaded["mujoco_loaded"] is False and loaded["gymnasium_loaded"] is False


@pytest.mark.sim
@pytest.mark.skipif(CLIENT_PYTHON_VARIABLE not in os.environ, reason=f"{CLIENT_PYTHON_VARIABLE} is not set")
def test_client_in_another_environment_drives_real_workers() -> None:
    """The client interpreter has another numpy than the simulator's environment and no mujoco at all."""
    loaded = run_client(os.environ[CLIENT_PYTHON_VARIABLE], "upstream")
    assert loaded["mujoco_loaded"] is False and loaded["gymnasium_loaded"] is False
    assert loaded["numpy"] != np.__version__
    assert isinstance(loaded["obs_dim"], int) and loaded["obs_dim"] > 0
