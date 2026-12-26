"""`scripts/render_episodes.py` draws the recorded poses of an evaluation as videos (pick bucket, Inspire)."""

import importlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from dexjoco_env.action_map import to_native
from dexjoco_env.eval_protocol import EvalScene
from dexjoco_env.evaluation import EpisodeResult, EvaluationResult
from dexjoco_env.messages import EndCause
from dexjoco_env.mujoco_sim import MujocoSimulation
from dexjoco_env.pose_file import save_poses
from dexjoco_env.simulation import INSPIRE, PICK_BUCKET
from dexjoco_env.version import checkout_state

pytestmark = pytest.mark.sim

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_episodes.py"
GL_ENVIRONMENT = {"MUJOCO_GL": "egl", **os.environ}
SCENES = (100_000_021, 100_000_022)
UNRECORDED_SCENE = 100_000_023
WIDTH, HEIGHT = 160, 112  # multiples of 16, which video encoders keep
STEPS = 10  # between the two rows: the arm moves visibly
OTHER_COMMIT = "deadbeef" * 5


@pytest.fixture(scope="module")
def gl_context() -> None:
    code = "import mujoco; mujoco.GLContext(16, 16).make_current()"
    probe = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=GL_ENVIRONMENT)
    if probe.returncode != 0:
        pytest.skip(f"no GL context with MUJOCO_GL={GL_ENVIRONMENT['MUJOCO_GL']}: {probe.stderr[-200:]}")


def save_record(path: Path, task: str, poses: tuple[NDArray[np.float32], ...]) -> None:
    episodes = tuple(
        EpisodeResult(EvalScene(seed, 0), False, len(rows) - 1, None, 0.0, EndCause.HORIZON, {})
        for seed, rows in zip(SCENES, poses, strict=True)
    )
    save_poses(path, EvaluationResult(task, INSPIRE, episodes), poses)


@pytest.fixture(scope="module")
def record(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two episodes of two rows: the reset pose and one after the arm has moved."""
    simulation = MujocoSimulation(PICK_BUCKET, INSPIRE)
    action = to_native(simulation.spec.action, np.ones(simulation.spec.action.dim))
    poses: list[NDArray[np.float32]] = []
    for seed in SCENES:
        simulation.reset(seed)
        rows = [simulation.pose()]
        for _ in range(STEPS):
            simulation.step(action)
        rows.append(simulation.pose())
        poses.append(np.array(rows, dtype=np.float32))
    path = tmp_path_factory.mktemp("record") / "poses.npz"
    save_record(path, PICK_BUCKET, tuple(poses))
    return path


def render(
    poses: Path, out: Path, *options: str, environment: dict[str, str] = GL_ENVIRONMENT
) -> subprocess.CompletedProcess[str]:
    size = ["--width", str(WIDTH), "--height", str(HEIGHT)]
    command = [sys.executable, str(SCRIPT), "--poses", str(poses), "--out", str(out), *size, *options]
    return subprocess.run(command, capture_output=True, text=True, env=environment)


def frames_of(video: Path) -> NDArray[np.uint8]:
    imageio: Any = importlib.import_module("imageio.v2")  # untyped library
    with imageio.get_reader(video) as reader:
        return np.array([np.asarray(frame) for frame in reader])


@pytest.mark.usefixtures("gl_context")
def test_every_recorded_episode_becomes_a_video_with_one_frame_per_pose(record: Path, tmp_path: Path) -> None:
    result = render(record, tmp_path / "videos")
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in (tmp_path / "videos").iterdir()) == [f"scene_{seed}.mp4" for seed in SCENES]
    for seed in SCENES:
        frames = frames_of(tmp_path / "videos" / f"scene_{seed}.mp4").astype(np.int16)
        assert frames.shape == (2, HEIGHT, WIDTH, 3)
        assert frames.std(axis=(1, 2)).min() > 1.0, "a frame of one colour shows no scene"
        assert np.abs(frames[1] - frames[0]).max() > 50, "both frames show the same pose"
    assert checkout_state().head[:7] not in result.stdout + result.stderr, "a warning although the commits agree"


@pytest.mark.usefixtures("gl_context")
def test_a_record_of_another_commit_is_drawn_with_a_warning_and_only_the_chosen_scene(
    record: Path, tmp_path: Path
) -> None:
    head = checkout_state().head
    with np.load(record, allow_pickle=False) as saved:
        arrays = {name: np.asarray(saved[name]) for name in saved.files}
    changed = {name: np.array(OTHER_COMMIT) for name, values in arrays.items() if values.tolist() == head}
    assert len(changed) == 1
    np.savez(tmp_path / "other.npz", **{**arrays, **changed})  # pyright: ignore[reportArgumentType]
    result = render(tmp_path / "other.npz", tmp_path / "videos", "--scene-seed", str(SCENES[1]))
    assert result.returncode == 0, result.stderr
    assert [p.name for p in (tmp_path / "videos").iterdir()] == [f"scene_{SCENES[1]}.mp4"]
    output = result.stdout + result.stderr
    assert OTHER_COMMIT[:7] in output and head[:7] in output, "the warning names both commits"


def test_a_scene_that_was_not_recorded_is_refused_before_the_simulation_is_built(tmp_path: Path) -> None:
    rows = np.zeros((2, 3), dtype=np.float32)
    save_record(tmp_path / "poses.npz", "no_such_task", (rows, rows))  # building its simulation would fail first
    without_gl = {**os.environ, "MUJOCO_GL": "disable"}  # nothing is drawn, so this also runs where EGL is missing
    result = render(
        tmp_path / "poses.npz", tmp_path / "videos", "--scene-seed", str(UNRECORDED_SCENE), environment=without_gl
    )
    assert result.returncode != 0
    last_line = result.stderr.strip().splitlines()[-1]
    assert last_line.startswith("ValueError") and str(UNRECORDED_SCENE) in last_line, result.stderr
