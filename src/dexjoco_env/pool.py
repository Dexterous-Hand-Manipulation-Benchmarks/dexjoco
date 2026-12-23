"""The method side: a vector env over worker processes, with the contract of `DexMachinaVecEnv`.

Only numpy and torch are imported here (no mujoco, no gymnasium): the workers run in the simulator's own Python
environment, started with its interpreter, and talk to this process through a socket pair.
"""

import math
import os
import socket
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Any, TypeVar

import numpy as np
import torch
from numpy.typing import NDArray
from vecenv_contract import AUTORESET_SAME_STEP, BoxSpace
from vecenv_contract import EndCauses as BaseEndCauses

from dexjoco_env.messages import Command, EndCause, ResetReply, StepReply, WorkerJob, from_wire
from dexjoco_env.progress import ProgressSample, no_progress
from dexjoco_env.reward import Reward, SuccessReward
from dexjoco_env.simulation import SimulationFactory
from dexjoco_env.spec import ACTION_LIMIT, TaskSpec

# One BLAS thread per worker: measured 1.8-2.5x faster steps than the default thread count.
SINGLE_THREAD_ENV = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
# Building a scene takes seconds; a step takes milliseconds. A worker silent for this long is hung.
REPLY_TIMEOUT_S = 300.0
CLOSE_TIMEOUT_S = 10.0
DEFAULT_REWARD = SuccessReward()

Reply = TypeVar("Reply")


@dataclass(frozen=True, slots=True)
class EndCauses(BaseEndCauses):
    """Why each env's episode ended in this step: one bool tensor of shape (num_envs,) per cause."""

    success: torch.Tensor
    horizon: torch.Tensor
    nan: torch.Tensor

    @property
    def terminated(self) -> torch.Tensor:
        return self.success | self.nan

    @property
    def truncated(self) -> torch.Tensor:
        return self.horizon


class DexJocoVecEnv:
    """Gymnasium-style vector env (duck-typed). Resets happen inside `step`, in the step the episode ends.

    The returned observation then belongs to the new episode and `info["final_obs"]` holds the ended episode's last
    one. A NaN end is terminated and its final observation is the last finite one.

    `info["log"]` has per-env float tensors about the episode that ended in this step, and NaN where none did: `nan` and
    `success` (1 or 0), `episode_length`, and the progress under the names of `spec.progress`. One convention for all of
    them, so a reduction over a step's rows is `nanmean`, which is the mean over the rows where `info["_final_obs"]` is
    True. For rewards computed outside the env, `info["step_progress"]` has the same progress tensors for the sample
    after this step (on an ending step, the ended episode's last sample; NaN only where the simulation diverged) and
    `info["obs_progress"]` for the state the returned observation shows (after an end, the new episode's reset state).
    `reset()` returns `obs_progress` in its info.
    """

    metadata: dict[str, Any] = {"autoreset_mode": AUTORESET_SAME_STEP}

    def __init__(
        self,
        factory: SimulationFactory,
        python: str,
        num_envs: int,
        run_seed: int,
        device: str = "cpu",
        reward: Reward = DEFAULT_REWARD,
        record_poses: bool = False,
    ) -> None:
        """`python` is the interpreter of the simulator's own environment, which the workers run in.

        `reward` is pickled to the workers, so it must be importable there (see `dexjoco_env.reward`).
        `record_poses` keeps every env's last pose in `poses`, e.g. to draw evaluated episodes later.
        """
        self.num_envs = num_envs
        self.record_poses = record_poses
        self._poses: list[NDArray[np.float32]] = [np.empty(0, np.float32)] * num_envs
        self.device = device
        self.total_env_steps = 0
        self._connections: list[Connection] = []
        self._processes: list[subprocess.Popen[bytes]] = []
        self._closed = False
        self._episode_started = [False] * num_envs
        try:
            for worker_id in range(num_envs):
                self._start_worker(python, WorkerJob(factory, reward, worker_id, run_seed, record_poses))
            specs = [self._receive(i, TaskSpec) for i in range(num_envs)]
            if any(spec != specs[0] for spec in specs):
                raise RuntimeError("The workers built different task specs; they must all run the same factory.")
        except BaseException:
            self.close()
            raise
        self.spec = specs[0]
        self.obs_dim = self.spec.observation.dim
        self.action_dim = self.spec.action.dim
        self.single_observation_space = BoxSpace.uniform(self.obs_dim, -math.inf, math.inf)
        self.single_action_space = BoxSpace.uniform(self.action_dim, -ACTION_LIMIT, ACTION_LIMIT)

    @property
    def poses(self) -> list[NDArray[np.float32]]:
        """Per env the pose after the last `step`, before an autoreset, or after `reset` or `reset_env`.

        On an ending step it is the ended episode's final pose; after a NaN end the last pose recorded before it. The
        reset pose of an episode that starts by autoreset is not recorded.
        """
        if not self.record_poses:
            raise RuntimeError("This pool does not record poses. Create it with record_poses=True.")
        return list(self._poses)

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if seed is not None or options is not None:
            raise ValueError(
                "DexJocoVecEnv.reset takes no seed or options: scene seeds follow from the run seed given at "
                "construction. Call reset() without arguments."
            )
        self._require_open()
        for worker_id in range(self.num_envs):
            self._send(worker_id, Command.RESET, b"")
        replies = [self._receive(i, ResetReply) for i in range(self.num_envs)]
        self._episode_started = [True] * self.num_envs
        self._keep_poses(replies)
        observations = [from_wire(r.observation) for r in replies]
        return self._tensor(observations), {"obs_progress": self._per_measure([r.progress for r in replies])}

    def reset_env(self, worker_id: int, scene_seed: int) -> NDArray[np.float32]:
        """Start a new episode of one env in the given scene (evaluation); training scenes come from `reset`/`step`."""
        self._require_open()
        if not 0 <= worker_id < self.num_envs:
            raise ValueError(f"worker_id {worker_id} is outside 0..{self.num_envs - 1}, the envs of this pool.")
        self._send(worker_id, Command.RESET_TO_SCENE, scene_seed)
        reply = self._receive(worker_id, ResetReply)
        self._keep_pose(worker_id, reply)
        observation = from_wire(reply.observation).copy()
        self._episode_started[worker_id] = True
        return observation

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self._require_open()
        if not all(self._episode_started):
            raise RuntimeError("step() before reset(): call reset() first, or reset_env() for every env.")
        if actions.shape != (self.num_envs, self.action_dim) or not bool(torch.isfinite(actions).all()):
            raise ValueError(
                f"Actions must be finite with shape ({self.num_envs}, {self.action_dim}), got shape "
                f"{tuple(actions.shape)}. Check the policy output for NaN."
            )
        rows = np.asarray(actions.detach().to("cpu", torch.float32), dtype=np.float32)
        for worker_id, row in enumerate(rows):
            self._send(worker_id, Command.STEP, row.tobytes())
        replies = [self._receive(i, StepReply) for i in range(self.num_envs)]
        self._keep_poses(replies)

        obs_rows = [from_wire(r.observation) for r in replies]
        final_rows = [
            obs_row if r.final_observation is None else from_wire(r.final_observation)
            for r, obs_row in zip(replies, obs_rows, strict=True)
        ]
        ended = torch.tensor([r.cause != EndCause.NONE for r in replies], device=self.device)
        obs, final_obs = self._tensor(obs_rows), self._tensor(final_rows)

        causes = EndCauses(
            *(self._flags(replies, cause) for cause in (EndCause.SUCCESS, EndCause.HORIZON, EndCause.NAN))
        )
        info: dict[str, Any] = {
            "final_obs": final_obs,
            "_final_obs": ended,
            "end_cause": causes,
            "log": {
                "nan": self._at_end(causes.nan.float(), ended),
                "success": self._at_end(causes.success.float(), ended),
                "episode_length": self._at_end(
                    torch.tensor([r.episode_length for r in replies], dtype=torch.float32, device=self.device), ended
                ),
                **self._per_measure([r.progress for r in replies]),
            },
            "step_progress": self._per_measure([r.step_progress for r in replies]),
            "obs_progress": self._per_measure([r.obs_progress for r in replies]),
        }
        reward = torch.tensor([r.reward for r in replies], dtype=torch.float32, device=self.device)
        self.total_env_steps += self.num_envs
        return obs, reward, causes.terminated, causes.truncated, info

    def __enter__(self) -> "DexJocoVecEnv":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        for connection in self._connections:
            try:
                connection.send((Command.CLOSE, b""))
            except OSError:  # the worker already exited
                pass
        deadline = time.monotonic() + CLOSE_TIMEOUT_S
        for process in self._processes:
            try:
                process.wait(max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for connection in self._connections:
            connection.close()
        self._connections, self._processes = [], []
        self._closed = True

    def _start_worker(self, python: str, job: WorkerJob) -> None:
        parent, child = socket.socketpair()
        command = [python, "-m", "dexjoco_env.worker", str(child.fileno())]
        process = subprocess.Popen(command, pass_fds=[child.fileno()], env={**os.environ, **SINGLE_THREAD_ENV})
        child.close()
        connection = Connection(parent.detach())
        self._connections.append(connection)
        self._processes.append(process)
        try:
            connection.send(job)
        except OSError:  # the worker exited before it could read its job
            raise self._worker_lost(job.worker_id) from None

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                "The pool is closed: a worker failed or close() was called. Replies of the failed call may be "
                "unread, so the pool is not reused; create a new DexJocoVecEnv."
            )

    def _send(self, worker_id: int, command: Command, payload: object) -> None:
        try:
            self._connections[worker_id].send((command, payload))
        except OSError:
            raise self._worker_lost(worker_id) from None

    def _receive(self, worker_id: int, expected: type[Reply]) -> Reply:
        """The next reply of one worker; any failure closes the pool, since the other workers' replies are unread."""
        connection = self._connections[worker_id]
        if not connection.poll(REPLY_TIMEOUT_S):
            self.close()
            raise TimeoutError(
                f"Worker {worker_id} sent nothing for {REPLY_TIMEOUT_S} s; it is probably hung. The pool is closed."
            )
        try:
            reply = connection.recv()
        # A dead worker shows up as EOFError on macOS and as ConnectionResetError on Linux.
        except (EOFError, ConnectionResetError):
            raise self._worker_lost(worker_id) from None
        if not isinstance(reply, expected):
            self.close()
            raise RuntimeError(
                f"Worker {worker_id} sent a {type(reply).__name__}, expected a {expected.__name__}: pool and worker "
                "are out of step. The pool is closed."
            )
        return reply

    def _worker_lost(self, worker_id: int) -> RuntimeError:
        process = self._processes[worker_id]
        self.close()
        return RuntimeError(
            f"Worker {worker_id} exited with code {process.returncode}; its traceback is in this process's stderr. "
            "If it is an import error, `python` is not the interpreter of the environment that has dexjoco_env "
            "and mujoco. The pool is closed."
        )

    def _keep_poses(self, replies: Sequence[StepReply | ResetReply]) -> None:
        for worker_id, reply in enumerate(replies):
            self._keep_pose(worker_id, reply)

    def _keep_pose(self, worker_id: int, reply: StepReply | ResetReply) -> None:
        if reply.pose is not None:
            self._poses[worker_id] = from_wire(reply.pose)

    def _tensor(self, rows: list[NDArray[np.float32]]) -> torch.Tensor:
        return torch.as_tensor(np.stack(rows), device=self.device)

    def _flags(self, replies: list[StepReply], cause: EndCause) -> torch.Tensor:
        return torch.tensor([r.cause == cause for r in replies], device=self.device)

    @staticmethod
    def _at_end(values: torch.Tensor, ended: torch.Tensor) -> torch.Tensor:
        return torch.where(ended, values, torch.nan)

    def _per_measure(self, rows: Sequence[ProgressSample | None]) -> dict[str, torch.Tensor]:
        """One float tensor per progress measure, NaN in the rows that have no values."""
        filled = [row if row is not None else no_progress(self.spec.progress) for row in rows]
        return {
            measure.name: torch.tensor([row[i] for row in filled], dtype=torch.float32, device=self.device)
            for i, measure in enumerate(self.spec.progress)
        }
