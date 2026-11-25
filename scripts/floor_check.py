"""The floor of a task: a policy that holds the home posture must not succeed.

`uv run python scripts/floor_check.py --task bimanual_microwave_cook --scenes 5` plays the first test scenes of
upstream's protocol with the constant home-target policy and prints one row per scene with the progress measures.
"""

import argparse
import sys

from dexjoco_bench.action_map import home_action
from dexjoco_bench.eval_protocol import eval_scenes
from dexjoco_bench.evaluation import EvaluationResult, constant_policy, evaluate
from dexjoco_bench.pool import DexJocoVecEnv
from dexjoco_bench.simulation import INSPIRE, PICK_BUCKET, UpstreamFactory
from dexjoco_bench.spec import ProgressMeasure

RUN_SEED = 0  # irrelevant for the test scenes; the pool needs one
MEASURE_WIDTH = 16


def table(result: EvaluationResult, measures: tuple[ProgressMeasure, ...]) -> str:
    names = [m.name for m in measures]
    header = f"{'scene seed':>10} {'success':>7} {'steps':>5} {'return':>6} " + " ".join(
        f"{name:>{MEASURE_WIDTH}}" for name in names
    )
    rows = [header + f" {'end':>8}"]
    for e in result.episodes:
        values = " ".join(f"{e.progress[name]:>{MEASURE_WIDTH}.3f}" for name in names)
        rows.append(
            f"{e.scene.scene_seed:>10} {e.success!s:>7} {e.steps:>5} {e.episode_return:>6.1f} {values} "
            f"{e.end_cause.name:>8}"
        )
    low, high = result.success_interval
    rows.append(
        f"{len(result.episodes)} scenes: success {result.success_rate:.1%}, Wilson 95% interval {low:.1%} to "
        f"{high:.1%} (evaluation noise of one checkpoint), diverged {result.diverged}"
    )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=PICK_BUCKET, help="an upstream task with an observation layout")
    parser.add_argument("--scenes", type=int, default=10, help="how many of the 150 test scenes to play")
    parser.add_argument("--workers", type=int, default=2, help="worker processes (about 2.5 GB of RAM each)")
    parser.add_argument("--worker-python", default=sys.executable, help="interpreter with mujoco and dexjoco_bench")
    args = parser.parse_args()
    env = DexJocoVecEnv(UpstreamFactory(args.task, INSPIRE), args.worker_python, args.workers, RUN_SEED)
    try:
        floor = constant_policy(home_action(env.spec.action))
        print(table(evaluate(env, floor, eval_scenes(args.task)[: args.scenes]), env.spec.progress))
    finally:
        env.close()


if __name__ == "__main__":
    main()
