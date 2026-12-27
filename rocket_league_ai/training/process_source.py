from __future__ import annotations

import subprocess
import sys
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime

from rocket_league_ai.communication.protocol import (
    Command,
    ProtocolError,
    StatsUpdate,
    WorkerStatus,
    decode_stats,
    encode_command,
)
from rocket_league_ai.dashboard.fake_data import build_fake_snapshot
from rocket_league_ai.dashboard.models import (
    DashboardEvent,
    DashboardSnapshot,
    ProcessInfo,
    ProcessState,
    RewardPoint,
    Severity,
    TrainingStatus,
)

_STATUS_MAP = {
    WorkerStatus.RUNNING: TrainingStatus.RUNNING,
    WorkerStatus.STOPPED: TrainingStatus.IDLE,
    WorkerStatus.COMPLETED: TrainingStatus.COMPLETED,
}


class WorkerProcessSource:
    """Dashboard source backed by a separate simulated training worker process."""

    live_updates = True

    def __init__(
        self,
        *,
        worker_arguments: Sequence[str] | None = None,
        worker_command: Sequence[str] | None = None,
        initial_timeout: float = 5.0,
    ) -> None:
        self._template = build_fake_snapshot()
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._closed = False
        self._error: str | None = None
        self._update: StatsUpdate | None = None
        self._chart_history = list(self._template.reward_history)
        self._events: deque[DashboardEvent] = deque(maxlen=8)
        self._stderr: deque[str] = deque(maxlen=20)

        command = list(worker_command) if worker_command is not None else [
            sys.executable,
            "-m",
            "rocket_league_ai.training.worker",
            *list(worker_arguments or ()),
        ]
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._record_event(Severity.INFO, "Worker", f"Training worker process started (PID {self._process.pid}).")
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_thread.start()
        threading.Thread(target=self._read_stdout, daemon=True).start()
        self._ready.wait(initial_timeout)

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

    def _set_error(self, message: str) -> None:
        with self._lock:
            if self._error is None:
                self._error = message
                self._record_event(Severity.ERROR, "Worker", message)
        if self._process.poll() is None:
            self._process.terminate()
        self._ready.set()

    def _stderr_tail(self) -> str:
        lines = [line.strip() for line in self._stderr if line.strip()]
        return " | ".join(lines[-3:])

    def _read_stdout(self) -> None:
        assert self._process.stdout is not None
        for raw_line in self._process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                update = decode_stats(line)
            except ProtocolError as exc:
                self._set_error(f"Training worker protocol error: {exc}")
                continue
            with self._lock:
                if self._closed:
                    return
                previous = self._update.stats.status if self._update is not None else None
                self._update = update
                point = RewardPoint(
                    iteration=update.chart.iteration,
                    average_reward=update.chart.average_reward,
                )
                if not self._chart_history or update.chart.iteration > self._chart_history[-1].iteration:
                    self._chart_history.append(point)
                elif update.chart.iteration == self._chart_history[-1].iteration:
                    self._chart_history[-1] = point
                status = update.stats.status
                if status is not previous:
                    if status is WorkerStatus.RUNNING:
                        self._record_event(Severity.INFO, "Training", "Training started in worker process.")
                    elif status is WorkerStatus.STOPPED and previous is not None:
                        self._record_event(Severity.INFO, "Training", "Training stopped in worker process.")
                    elif status is WorkerStatus.COMPLETED:
                        self._record_event(Severity.INFO, "Training", "Training completed in worker process.")
            self._ready.set()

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

    def _read_stderr(self) -> None:
        assert self._process.stderr is not None
        for line in self._process.stderr:
            self._stderr.append(line)

    def send_command(self, command: Command | str) -> None:
        payload = encode_command(Command(command))
        with self._lock:
            if self._error is not None:
                raise RuntimeError(self._error)
            if self._closed or self._process.poll() is not None:
                raise RuntimeError("Training worker process is not running")
            assert self._process.stdin is not None
            try:
                self._process.stdin.write(payload)
                self._process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError(f"Could not send {command} to training worker: {exc}") from exc

    def snapshot(self) -> DashboardSnapshot:
        with self._lock:
            error = self._error
            update = self._update
            events = tuple(self._events)
            history = tuple(self._chart_history)
        if error is not None:
            raise RuntimeError(error)
        if update is None:
            raise RuntimeError("Training worker has not produced stats yet")

        stats = update.stats
        worker_alive = self._process.poll() is None
        if stats.status is WorkerStatus.RUNNING and worker_alive:
            process_state = ProcessState.RUNNING
        elif worker_alive:
            process_state = ProcessState.STOPPED
        else:
            process_state = ProcessState.ERROR

        base = self._template
        recent_events = tuple(sorted((*events, *base.recent_events), key=lambda event: event.timestamp, reverse=True))
        return replace(
            base,
            experiment_description=(
                "Simulated training worker process output. Rewards, networks, checkpoints, "
                "evaluations, and resource values are demo data."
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
            recent_events=recent_events,
            is_demo=True,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except OSError:
                pass
        if self._process.poll() is None:
            try:
                self._process.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=1.5)
        for stream in (self._process.stdout, self._process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
