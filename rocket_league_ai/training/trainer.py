"""The training worker: one training run with a control surface.

rlgym-learn's ``LearningCoordinator`` is a terminal program rather than a
library. It spawns its environment processes in the constructor, runs its loop
inside ``start()``, and reads pause, checkpoint and quit as keystrokes on stdin.
A worker whose stdin is the IPC pipe cannot also be that keyboard, so this
worker keeps the same shape of loop, one iteration at a time, and exposes pause,
resume, stop and checkpoint as calls the supervisor can make.

The worker owns the loop, the state machine, the metric log and the checkpoint
cadence. What it does not own is the learning itself: the actor, the critic, the
reward functions and the PPO parameter values arrive through a backend, so none
of them live in this module.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from rocket_league_ai.communication.messages import encode
from rocket_league_ai.training.metrics import TRAINING, MetricsLog


class TrainerState(StrEnum):
    """Where a training run is. Only these values are ever reported."""

    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


class TrainerError(RuntimeError):
    """A control request that does not fit the run's current state."""


@dataclass(frozen=True)
class IterationResult:
    """What one training iteration produced."""

    iteration: int
    metrics: dict[str, float] = field(default_factory=dict)
    timesteps: int = 0
    episodes: int = 0
    #: Set when the backend has nothing left to run, which ends the run cleanly
    #: rather than as a failure or as a loop with nothing in it.
    finished: bool = False


@dataclass(frozen=True)
class CheckpointRef:
    """A published checkpoint: its id and where it landed."""

    id: str
    path: str


class TrainerBackend(Protocol):
    """The learning half, supplied by whoever owns the algorithm.

    ``run_iteration`` blocks for as long as one iteration takes. The worker
    checks for pause and stop between calls, which is the boundary the
    specification asks for, so a pause never interrupts an iteration mid-way.
    """

    @property
    def iteration(self) -> int: ...

    def run_iteration(self) -> IterationResult: ...

    def close(self) -> None: ...


#: Receives one already-encoded protocol line.
Emit = Callable[[str], None]
#: Publishes a checkpoint for an iteration and returns where it landed.
CheckpointWriter = Callable[[int, str], CheckpointRef]


class Trainer:
    """Drives one training run and reports what actually happened."""

    def __init__(
        self,
        backend: TrainerBackend,
        *,
        target_iterations: int,
        metrics: MetricsLog | None = None,
        save_checkpoint: CheckpointWriter | None = None,
        save_every: int = 0,
        emit: Emit | None = None,
    ) -> None:
        if target_iterations < 1:
            raise TrainerError("target_iterations must be at least 1")
        if save_every < 0:
            raise TrainerError("save_every cannot be negative")
        self._backend = backend
        self._target_iterations = target_iterations
        self._metrics = metrics if metrics is not None else MetricsLog(TRAINING)
        self._save_checkpoint = save_checkpoint
        self._save_every = save_every
        self._emit_line = emit
        self._state = TrainerState.IDLE
        self._lock = threading.Lock()
        self._detail = "not started"

    # -- what the supervisor asks about -----------------------------------

    @property
    def state(self) -> TrainerState:
        with self._lock:
            return self._state

    @property
    def detail(self) -> str:
        with self._lock:
            return self._detail

    @property
    def iteration(self) -> int:
        return self._backend.iteration

    @property
    def metrics(self) -> MetricsLog:
        return self._metrics

    # -- what the supervisor asks it to do --------------------------------

    def start(self) -> None:
        self._move(
            {TrainerState.IDLE: TrainerState.RUNNING},
            TrainerState.RUNNING,
            "training",
        )

    def pause(self) -> None:
        self._move(
            {TrainerState.RUNNING: TrainerState.PAUSED},
            TrainerState.PAUSED,
            "paused at the last iteration boundary",
        )

    def resume(self) -> None:
        self._move(
            {TrainerState.PAUSED: TrainerState.RUNNING},
            TrainerState.RUNNING,
            "training",
        )

    def stop(self) -> None:
        """Ask the loop to stop. A running iteration is allowed to finish."""
        self._move(
            {TrainerState.RUNNING: TrainerState.IDLE, TrainerState.PAUSED: TrainerState.IDLE},
            TrainerState.IDLE,
            "stopped",
        )

    def save(self, note: str = "", *, explicit: bool = False) -> CheckpointRef | None:
        """Publish a checkpoint now.

        Without a writer there is nothing to publish, which is a warning during
        a run and an error when someone asked for it by name. A writer that
        fails is reported and does not take the run down.
        """
        if self._save_checkpoint is None:
            message = "checkpointing is not configured for this run"
            if explicit:
                self._emit("error", {"message": message, "source": "trainer"})
            else:
                self._log(message)
            return None
        try:
            reference = self._save_checkpoint(self._backend.iteration, note)
        except Exception as exc:  # a writer that fails must not kill the worker
            self._emit(
                "error",
                {"message": f"checkpoint for iteration {self._backend.iteration} failed: {exc}", "source": "trainer"},
            )
            return None
        self._emit(
            "checkpoint_saved",
            {"checkpoint": reference.id, "iteration": self._backend.iteration, "path": reference.path},
        )
        return reference

    # -- the loop ---------------------------------------------------------

    def run(self, max_iterations: int | None = None) -> int:
        """Run iterations until the run stops, pauses, completes or fails.

        Returns how many iterations this call performed, so a caller can keep
        the process responsive between batches.
        """
        done = 0
        while max_iterations is None or done < max_iterations:
            if self.state is not TrainerState.RUNNING:
                break
            try:
                result = self._backend.run_iteration()
            except Exception as exc:
                self._fail(exc)
                raise
            self._record(result)
            done += 1
            if result.finished:
                self._complete("every environment has closed")
                break
            if result.iteration >= self._target_iterations:
                self._complete()
                break
            if self._save_every and result.iteration % self._save_every == 0:
                self.save(f"iteration {result.iteration}")
        return done

    def close(self) -> None:
        self._backend.close()

    # -- internals --------------------------------------------------------

    def _record(self, result: IterationResult) -> None:
        values: dict[str, float] = {}
        dropped: list[str] = []
        for name, value in result.metrics.items():
            number = float(value)
            if math.isfinite(number):
                values[name] = number
            else:
                # A loss can go to NaN or inf during a run. It cannot be sent as
                # JSON, and it is not a number the page can draw, so it is
                # reported and left out rather than taking the worker down.
                dropped.append(name)
        self._metrics.append(result.iteration, values)
        payload: dict[str, Any] = {"iteration": result.iteration}
        payload.update(values)
        payload["timesteps"] = result.timesteps
        payload["episodes"] = result.episodes
        self._emit("metrics", {"metrics": payload})
        if dropped:
            self._log(f"{', '.join(sorted(dropped))} was not finite and was left out of iteration {result.iteration}")

    def _complete(self, detail: str = "reached the target iteration") -> None:
        self._set(TrainerState.COMPLETED, detail)
        self.save("final")

    def _fail(self, exc: Exception) -> None:
        self._set(TrainerState.FAILED, f"{type(exc).__name__}: {exc}")
        self._emit("error", {"message": str(exc), "source": "trainer"})

    def _move(
        self,
        allowed: dict[TrainerState, TrainerState],
        target: TrainerState,
        detail: str,
    ) -> None:
        with self._lock:
            current = self._state
            if current not in allowed:
                raise TrainerError(f"cannot move from {current.value} to {target.value}")
            self._state = allowed[current]
            self._detail = detail
        self._emit("status", {"status": target.value, "detail": detail})

    def _set(self, state: TrainerState, detail: str) -> None:
        with self._lock:
            self._state = state
            self._detail = detail
        self._emit("status", {"status": state.value, "detail": detail})

    def _log(self, message: str) -> None:
        self._emit("log", {"level": "warning", "source": "trainer", "message": message})

    def _emit(self, message_type: str, payload: dict[str, Any]) -> None:
        if self._emit_line is None:
            return
        self._emit_line(encode(message_type, payload))
