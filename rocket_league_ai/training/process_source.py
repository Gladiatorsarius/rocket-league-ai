from __future__ import annotations

import contextlib
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from rocket_league_ai.communication.protocol import (
    Command,
    ProtocolError,
    StatsUpdate,
    WorkerStatus,
    decode_stats,
    encode_command,
)
from rocket_league_ai.dashboard.models import (
    DashboardEvent,
    DashboardSnapshot,
    ProcessInfo,
    ProcessState,
    ResourceUsage,
    RewardPoint,
    Severity,
    SourceNotReady,
    TrainingStatus,
)

_STATUS_MAP = {
    WorkerStatus.RUNNING: TrainingStatus.RUNNING,
    WorkerStatus.STOPPED: TrainingStatus.IDLE,
    WorkerStatus.COMPLETED: TrainingStatus.COMPLETED,
}

#: Panels the worker protocol does not report yet. They are marked, not filled in.
_UNIMPLEMENTED_SECTIONS = ("checkpoints", "evaluations", "networks", "rewards", "resources")


def _looks_like_json(line: str) -> bool:
    """True when a line claims to be a protocol message."""
    return line.startswith("{")


class WorkerProcessSource:
    """Dashboard source backed by a separate simulated training worker process."""

    live_updates = True
    #: The worker protocol carries start and stop only; the GUI disables the rest.
    supported_commands = frozenset({"start", "stop"})

    #: Refuse absurd lines instead of letting a runaway worker exhaust memory.
    max_line_characters = 1 << 20
    #: How long a worker may stay silent before the GUI reports it as broken.
    ready_timeout = 30.0
    #: Upper bound on chart points kept in memory (one per reported iteration).
    max_chart_points = 5000

    def __init__(
        self,
        *,
        worker_arguments: Sequence[str] | None = None,
        worker_command: Sequence[str] | None = None,
        ready_timeout: float | None = None,
        experiment_name: str = "",
        target_iterations: int = 0,
        process_factory: Any = None,
    ) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._error: str | None = None
        self._update: StatsUpdate | None = None
        self._started_at = time.monotonic()
        if ready_timeout is not None:
            self.ready_timeout = ready_timeout
        self._chart_history: deque[RewardPoint] = deque(maxlen=self.max_chart_points)
        self._experiment_name = experiment_name
        self._target_iterations = target_iterations
        self._events: deque[DashboardEvent] = deque(maxlen=8)
        self._stderr: deque[str] = deque(maxlen=20)
        self._outbox: queue.Queue[str | None] = queue.Queue(maxsize=64)

        command = list(worker_command) if worker_command is not None else [
            sys.executable,
            "-m",
            "rocket_league_ai.training.worker",
            *list(worker_arguments or ()),
        ]
        self._process = (process_factory or subprocess.Popen)(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._record_event(
            Severity.INFO, "Worker", f"Training worker process started (PID {self._process.pid})."
        )
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_thread.start()
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._write_commands, daemon=True).start()

    @classmethod
    def for_real_run(
        cls,
        config_path: str,
        *,
        runs_folder: str,
        processes: int,
        iterations: int,
        save_every: int | None = None,
        ready_timeout: float | None = None,
        experiment_name: str = "",
        target_iterations: int = 0,
    ) -> WorkerProcessSource:
        """A source over a real training run, started as its own worker process."""
        from rocket_league_ai.training.command import worker_command

        return cls(
            worker_command=worker_command(
                config_path,
                runs_folder=runs_folder,
                processes=processes,
                iterations=iterations,
                save_every=save_every,
            ),
            ready_timeout=ready_timeout,
            experiment_name=experiment_name,
            target_iterations=target_iterations,
        )

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def process(self) -> subprocess.Popen[str]:
        return self._process

    def _record_event(self, severity: Severity, source: str, message: str) -> None:
        if self._events and self._events[0].message == message and self._events[0].severity is severity:
            return
        self._events.appendleft(
            DashboardEvent(timestamp=datetime.now(), severity=severity, source=source, message=message)
        )

    def _record_warning(self, message: str) -> None:
        """Note a line that is not a protocol message without stopping the run."""
        with self._lock:
            self._events.append(
                DashboardEvent(
                    timestamp=datetime.now(),
                    severity=Severity.WARNING,
                    source="Training worker",
                    message=message,
                )
            )

    def _set_error(self, message: str) -> None:
        with self._lock:
            if self._error is None:
                self._error = message
                self._record_event(Severity.ERROR, "Worker", message)
        if self._process.poll() is None:
            self._process.terminate()

    def _stderr_tail(self) -> str:
        lines = [line.strip() for line in self._stderr if line.strip()]
        return " | ".join(lines[-3:])

    def _read_stdout(self) -> None:
        assert self._process.stdout is not None
        try:
            for raw_line in self._process.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                if len(line) > self.max_line_characters:
                    self._set_error(
                        "Training worker protocol error: message exceeded "
                        f"{self.max_line_characters} characters"
                    )
                    continue
                if not _looks_like_json(line):
                    # Something the library printed on the protocol stream. It is
                    # reported and skipped; the run itself may be fine.
                    self._record_warning(f"Training worker wrote a line that is not a message: {line[:200]}")
                    continue
                try:
                    update = decode_stats(line)
                except ProtocolError as exc:
                    self._set_error(f"Training worker protocol error: {exc}")
                    continue
                self._apply(update)
        except Exception as exc:  # a dead reader thread would freeze the dashboard silently
            self._set_error(f"Training worker output could not be read: {exc}")
            return

        exit_code = self._process.wait()
        with self._lock:
            closed = self._closed
            error = self._error
        if closed:
            return
        self._stderr_thread.join(timeout=0.5)
        stderr = self._stderr_tail()
        message = f"Training worker exited with code {exit_code}"
        if stderr:
            message += f": {stderr}"
        if error is None:
            self._set_error(message)
        else:
            self._set_error(f"{error} ({message})")

    def _apply(self, update: StatsUpdate) -> None:
        point = (
            None
            if update.chart is None
            else RewardPoint(iteration=update.chart.iteration, average_reward=update.chart.average_reward)
        )
        with self._lock:
            if self._closed:
                return
            previous = self._update.stats.status if self._update is not None else None
            self._update = update
            if point is not None:
                if not self._chart_history or point.iteration < self._chart_history[-1].iteration:
                    # A restarted run counts from a lower iteration; start a new series.
                    self._chart_history.clear()
                    self._chart_history.append(point)
                elif point.iteration > self._chart_history[-1].iteration:
                    self._chart_history.append(point)
                else:
                    self._chart_history[-1] = point
            status = update.stats.status
            if status is not previous:
                if status is WorkerStatus.RUNNING:
                    self._record_event(Severity.INFO, "Training", "Training started in worker process.")
                elif status is WorkerStatus.STOPPED and previous is not None:
                    self._record_event(Severity.INFO, "Training", "Training stopped in worker process.")
                elif status is WorkerStatus.COMPLETED:
                    self._record_event(Severity.INFO, "Training", "Training completed in worker process.")

    def _read_stderr(self) -> None:
        assert self._process.stderr is not None
        try:
            for line in self._process.stderr:
                self._stderr.append(line)
        except Exception:
            # Losing stderr only costs diagnostics; stdout still drives the dashboard.
            return

    def _write_commands(self) -> None:
        assert self._process.stdin is not None
        while True:
            payload = self._outbox.get()
            if payload is None:
                return
            try:
                self._process.stdin.write(payload)
                self._process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                self._set_error(f"Could not send a command to the training worker: {exc}")
                return

    def send_command(self, command: Command | str) -> None:
        payload = encode_command(Command(command))
        with self._lock:
            if self._error is not None:
                raise RuntimeError(self._error)
            if self._closed or self._process.poll() is not None:
                raise RuntimeError("Training worker process is not running")
        try:
            self._outbox.put_nowait(payload)
        except queue.Full as exc:
            raise RuntimeError("Training worker command queue is full") from exc

    def snapshot(self) -> DashboardSnapshot:
        with self._lock:
            error = self._error
            update = self._update
            events = tuple(self._events)
            history = tuple(self._chart_history)
        if error is not None:
            raise RuntimeError(error)
        if update is None:
            if time.monotonic() - self._started_at > self.ready_timeout:
                raise RuntimeError(
                    f"Training worker did not report within {self.ready_timeout:.0f} seconds"
                )
            raise SourceNotReady("the training worker has not reported yet")

        stats = update.stats
        worker_alive = self._process.poll() is None
        if stats.status is WorkerStatus.RUNNING and worker_alive:
            process_state = ProcessState.RUNNING
        elif worker_alive:
            process_state = ProcessState.STOPPED
        else:
            process_state = ProcessState.ERROR

        return DashboardSnapshot(
            experiment_name=self._experiment_name,
            experiment_description=(
                "Numbers reported by the training worker process. Panels it does not report yet are marked."
            ),
            training_status=_STATUS_MAP[stats.status],
            ppo_iteration=stats.ppo_iteration,
            total_environment_steps=stats.total_environment_steps,
            total_episodes=stats.total_episodes,
            elapsed_seconds=stats.elapsed_seconds,
            eta_seconds=stats.eta_seconds,
            steps_per_second=stats.steps_per_second,
            parallel_environments=stats.parallel_environments,
            average_training_reward=stats.average_training_reward,
            reward_history=history,
            training_process=ProcessInfo(
                role="Training",
                state=process_state,
                pid=self._process.pid,
                detail=f"Simulated training worker · {stats.parallel_environments} environments",
            ),
            observer_process=ProcessInfo(
                role="Observer",
                state=ProcessState.UNAVAILABLE,
                detail="Observer process is not implemented in this milestone",
            ),
            recent_events=tuple(sorted(events, key=lambda event: event.timestamp, reverse=True)),
            is_demo=False,
            unimplemented_sections=_UNIMPLEMENTED_SECTIONS,
            target_iterations=self._target_iterations,
            latest_checkpoint=None,
            best_checkpoint=None,
            latest_evaluation=None,
            best_evaluation=None,
            resources=ResourceUsage(),
            reward_configuration="",
            rewards=(),
            networks=(),
            latest_log_path="",
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        with contextlib.suppress(queue.Full):
            self._outbox.put_nowait(None)
        if self._process.stdin is not None:
            with contextlib.suppress(OSError):
                self._process.stdin.close()
        if self._process.poll() is None:
            try:
                self._process.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        self._process.wait(timeout=1.5)
        for stream in (self._process.stdout, self._process.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
