"""Draws recorded evaluation episodes as videos. Runs in this repository's environment (`--extra sim`).

    MUJOCO_GL=egl uv run python scripts/render_episodes.py --poses poses.npz --out videos --scene-seed 10001000 10001003

`poses.npz` comes from `dexjoco_env.pose_file.save_poses`. The physics does not run: every frame is a recorded pose, so
the video shows exactly what was evaluated, including the final state.
"""

import argparse
import importlib
from pathlib import Path
from typing import Any

from dexjoco_env.mujoco_sim import MujocoSimulation
from dexjoco_env.pose_file import PoseRecord, load_poses
from dexjoco_env.version import checkout_state

mujoco: Any = importlib.import_module("mujoco")  # untyped libraries
imageio: Any = importlib.import_module("imageio.v2")

DEFAULT_CAMERAS = {"pick_bucket": "front", "bimanual_microwave_cook": "back"}


def render_episode(
    simulation: MujocoSimulation, renderer: Any, record: PoseRecord, index: int, camera: str, path: Path
) -> None:
    with imageio.get_writer(path, fps=round(1.0 / simulation.spec.control_dt), codec="libx264") as video:
        for pose in record.poses[index]:
            simulation.show_pose(record.scene_seeds[index], pose)
            renderer.update_scene(simulation.data, camera=camera)
            video.append_data(renderer.render())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="directory for scene_<seed>.mp4")
    parser.add_argument("--scene-seed", type=int, nargs="*", help="default: every recorded episode")
    parser.add_argument("--camera", help="a camera of the MuJoCo model")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    record = load_poses(args.poses)
    seeds = args.scene_seed or record.scene_seeds
    missing = sorted(set(seeds) - set(record.scene_seeds))
    if missing:
        raise ValueError(f"{args.poses} has no episode for the scenes {missing}; it has {record.scene_seeds}.")
    code = checkout_state()
    if (code.head, code.simulator_head) != (record.dexjoco_env_head, record.simulator_head):
        print(
            f"[WARNING] {args.poses} was recorded at dexjoco_env {record.dexjoco_env_head[:12]} with simulator "
            f"{record.simulator_head[:12]}, this checkout is at {code.head[:12]} with {code.simulator_head[:12]}: "
            "the scenes may be built differently (e.g. the table height). Check out those commits to be sure."
        )
    args.out.mkdir(parents=True, exist_ok=True)
    camera = args.camera or DEFAULT_CAMERAS[record.task]
    simulation = MujocoSimulation(record.task, record.hand)
    renderer = mujoco.Renderer(simulation.model, height=args.height, width=args.width)
    try:
        for seed in seeds:
            path = args.out / f"scene_{seed}.mp4"
            render_episode(simulation, renderer, record, record.scene_seeds.index(seed), camera, path)
            print(f"[INFO] {path}")
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
