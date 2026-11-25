"""Prints upstream's own 80-dim state and mask of one scene as JSON. A subprocess: its runtime.py sets env vars."""

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

# runtime.py defaults to EGL, which the mujoco import rejects on macOS; the renderer is switched off below anyway.
os.environ.setdefault("MUJOCO_GL", "glfw")
task, hand, seed, evaluation_dir = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(evaluation_dir))
runtime: Any = importlib.import_module("runtime")
upstream = runtime.Runtime(task, hand, seed, "grouped80_v1", render=False)
observation = upstream.observation()
print(json.dumps({"state": observation["state"].tolist(), "mask": observation["state_mask"].tolist()}))
