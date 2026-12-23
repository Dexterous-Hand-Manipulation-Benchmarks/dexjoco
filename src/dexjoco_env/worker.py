"""One env in one process: `python -m dexjoco_env.worker <fd>`; the pool in `pool.py` starts these."""

import sys
from multiprocessing.connection import Connection

import numpy as np
from numpy.typing import NDArray

from dexjoco_env.action_map import to_native
from dexjoco_env.messages import Command, EndCause, ResetReply, StepReply, WorkerJob, from_wire, to_wire
from dexjoco_env.progress import ProgressSample, ProgressTracker
from dexjoco_env.reward import Reward, StepView
from dexjoco_env.simulation import Simulation, SimulationDiverged
from dexjoco_env.spec import TaskSpec


class Worker:
    """An env with same-step autoreset: seeds, reward, episode ends."""

    def __init__(
        self, simulation: Simulation, reward: Reward, worker_id: int, run_seed: int, record_poses: bool = False
    ) -> None:
        self.spec: TaskSpec = simulation.spec
        self._simulation = simulation
        self._reward = reward
        self._worker_id = worker_id
        self._run_seed = run_seed
        self._record_poses = record_poses
        self._episodes = 0
        self._length = 0
        self._progress = ProgressTracker(self.spec.progress)
        self._observation: NDArray[np.float64] | None = None

    def reset(self) -> NDArray[np.float64]:
        seed = self.spec.seeds.scene_seed(self._run_seed, self._worker_id, self._episodes)
        self._episodes += 1
        return self.reset_to_scene(seed)

    def progress(self) -> ProgressSample:
        """The sample of the state the last returned observation shows."""
        return self._simulation.progress()

    def pose(self) -> bytes | None:
        """The current state's pose if poses are recorded."""
        return to_wire(self._simulation.pose()) if self._record_poses else None

    def reset_to_scene(self, scene_seed: int) -> NDArray[np.float64]:
        """Start an episode in the given scene (evaluation); the training seed sequence does not advance."""
        self._length = 0
        self._progress.reset()
        self._observation = self._simulation.reset(scene_seed)
        return self._observation

    def step(self, action: NDArray[np.float32]) -> StepReply:
        if self._observation is None:
            raise RuntimeError("step() before reset(): call reset() first.")
        try:
            result = self._simulation.step(to_native(self.spec.action, action))
        except SimulationDiverged:
            # No usable observation exists; the last finite one is the final observation. Never bootstrap from it:
            # a NaN end is reported as terminated.
            return self._end(EndCause.NAN, 0.0, self._observation, None, None)
        self._length += 1
        self._observation = result.observation
        self._progress.update(result.progress)
        reward = self._reward(StepView(result.observation, result.success, self._length))
        pose = self.pose()  # before an autoreset replaces the state
        if result.success:  # success wins over the horizon on the same step
            return self._end(EndCause.SUCCESS, reward, result.observation, result.progress, pose)
        if self._length >= self.spec.horizon:
            return self._end(EndCause.HORIZON, reward, result.observation, result.progress, pose)
        return StepReply(
            to_wire(result.observation), None, reward, EndCause.NONE, 0, None, result.progress, result.progress, pose
        )

    def _end(
        self,
        cause: EndCause,
        reward: float,
        final: NDArray[np.float64],
        last_sample: ProgressSample | None,
        pose: bytes | None,
    ) -> StepReply:
        length, progress = self._length, self._progress.summary()
        observation = to_wire(self.reset())
        return StepReply(
            observation, to_wire(final), reward, cause, length, progress, last_sample, self._simulation.progress(), pose
        )


def serve(connection: Connection) -> None:
    job: WorkerJob = connection.recv()
    worker = Worker(job.factory(), job.reward, job.worker_id, job.run_seed, job.record_poses)
    connection.send(worker.spec)
    while True:
        command, payload = connection.recv()
        if command is Command.RESET:
            connection.send(ResetReply(to_wire(worker.reset()), worker.progress(), worker.pose()))
        elif command is Command.RESET_TO_SCENE:
            connection.send(ResetReply(to_wire(worker.reset_to_scene(payload)), worker.progress(), worker.pose()))
        elif command is Command.STEP:
            connection.send(worker.step(from_wire(payload)))
        else:
            return


if __name__ == "__main__":
    serve(Connection(int(sys.argv[1])))
