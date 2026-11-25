"""The floor of the pick bucket task: a policy that holds the home posture must not succeed.

`uv run python scripts/floor_check.py --scenes 10` plays the first test scenes of upstream's protocol with the
constant home-target policy and prints one row per scene with the progress measures.
"""

import argparse
import sys

from dexjoco_bench.action_map import home_action
from dexjoco_bench.eval_protocol import eval_scenes
from dexjoco_bench.evaluation import EvaluationResult, constant_policy, evaluate
from dexjoco_bench.pool import DexJocoVecEnv
from dexjoco_bench.simulation import UpstreamFactory

TASK, HAND = "pick_bucket", "inspire"
RUN_SEED = 0  # irrelevant for the test scenes; the pool needs one
HEADER = (
    f"{'scene seed':>10} {'success':>7} {'steps':>5} {'return':>6} {'min hand-food [m]':>17} "
    f"{'max food z [m]':>14} {'in bucket':>9} {'max lift [m]':>12} {'end':>8}"
)


def table(result: EvaluationResult) -> str:
    rows = [HEADER]
    for e in result.episodes:
        p = e.progress
        rows.append(
            f"{e.scene.scene_seed:>10} {e.success!s:>7} {e.steps:>5} {e.episode_return:>6.1f} "
            f"{p['min_hand_food_distance']:>17.3f} {p['max_food_height']:>14.3f} {p['food_in_bucket'] == 1.0!s:>9} "
            f"{p['max_bucket_lift']:>12.3f} {e.end_cause.name:>8}"
        )
    rows.append(
        f"{len(result.episodes)} scenes: success {result.success_rate:.0%} +- {result.standard_error:.0%} "
        f"(binomial SE), diverged {result.diverged}"
    )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=10, help="how many of the 150 test scenes to play")
    parser.add_argument("--workers", type=int, default=2, help="worker processes (about 2 GB of RAM each)")
    parser.add_argument("--worker-python", default=sys.executable, help="interpreter with mujoco and dexjoco_bench")
    args = parser.parse_args()
    env = DexJocoVecEnv(UpstreamFactory(TASK, HAND), args.worker_python, args.workers, RUN_SEED)
    try:
        floor = constant_policy(home_action(env.spec.action))
        print(table(evaluate(env, floor, eval_scenes(TASK)[: args.scenes])))
    finally:
        env.close()


if __name__ == "__main__":
    main()
