"""The GUI's handle on an evaluation process.

The page never plays a checkpoint itself: it asks this service to start one, it
can ask it to cancel, and it reads how far the run has got. The evaluation runs in
its own process, so a run that takes minutes cannot freeze the window, and a cancel
reaches the process rather than the event loop.

A cancel is a request, not a state: the run stops at the end of the episode it is
playing, so the service says "cancelling" until the process says it stopped.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, Queue
from typing import Any

from rocket_league_ai.evaluation.command import evaluation_command
from rocket_league_ai.evaluation.results import EvaluationError, EvaluationResult, ResultStore


class EvaluationServiceError(RuntimeError):
    """An evaluation cannot be started or reached."""


@dataclass(frozen=True)
class EvaluationProgress:
    """What the page shows about the run it started."""

    #: idle, running, cancelling, finished, cancelled or failed.
    state: str = "idle"
    checkpoint: str = ""
    completed: int = 0
    total: int = 0
    message: str = ""
    average_return: float | None = None
    win_rate: float | None = None

    @property
    def active(self) -> bool:
        return self.state in ("running", "cancelling")

    @property
    def fraction(self) -> float:
        if not self.total:
            return 0.0
        return min(1.0, max(0.0, self.completed / self.total))


@dataclass(frozen=True)
class QueuedRun:
    """One checkpoint waiting its turn, with the settings it will run with."""

    checkpoint: str
    episodes: int | None = None
    seed: int | None = None
    #: The checkpoint this one plays against, or None to play alone.
    opponent: str | None = None
    #: waiting, running, finished, cancelled or failed.
    state: str = "waiting"
    message: str = ""


@dataclass
class _Run:
    process: subprocess.Popen[str]
    progress: EvaluationProgress
    index: int


class EvaluationService:
    """Starts one evaluation process at a time and reports what it says."""

    def __init__(self, *, python: str | None = None) -> None:
        self._python = python
        self._run: _Run | None = None
        self._queue: list[QueuedRun] = []
        self._experiment_root: Path | None = None
        self._config_path: Path | None = None
        self._lock = threading.Lock()
        self._lines: Queue[str | None] = Queue()

    # -- what the page asks ------------------------------------------------

    def progress(self) -> EvaluationProgress:
        with self._lock:
            return self._run.progress if self._run is not None else EvaluationProgress()

    def results(self, experiment_root: str | Path) -> tuple[EvaluationResult, ...]:
        """Every stored result for one experiment, newest first."""
        return tuple(result for _, result in self.entries(experiment_root))

    def entries(self, experiment_root: str | Path) -> tuple[tuple[Path, EvaluationResult], ...]:
        """Every stored result with the file it lives in, newest first."""
        store = ResultStore(Path(experiment_root) / "evaluations")
        try:
            return store.entries()
        except (OSError, ValueError):
            return ()

    def best(self, experiment_root: str | Path) -> Path | None:
        """The result marked as the best one, if any."""
        return ResultStore(Path(experiment_root) / "evaluations").best()

    def mark_best(self, experiment_root: str | Path, path: str | Path) -> Path:
        """Mark one recorded result as the best. The person chooses; nothing scores it."""
        store = ResultStore(Path(experiment_root) / "evaluations")
        try:
            return store.mark_best(path)
        except EvaluationError as exc:
            raise EvaluationServiceError(str(exc)) from exc

    def clear_best(self, experiment_root: str | Path) -> None:
        ResultStore(Path(experiment_root) / "evaluations").clear_best()

    # -- the queue --------------------------------------------------------

    def enqueue(
        self,
        config_path: str | Path,
        items: Sequence[QueuedRun],
        *,
        experiment_root: str | Path,
    ) -> tuple[QueuedRun, ...]:
        """Add checkpoints to the queue, and start the first one if nothing is running."""
        if not items:
            raise EvaluationServiceError("there is nothing to queue")
        for item in items:
            if not item.checkpoint.strip():
                raise EvaluationServiceError("every queued evaluation needs a checkpoint")
        with self._lock:
            self._config_path = Path(config_path)
            self._experiment_root = Path(experiment_root)
            self._queue.extend(items)
        self._advance()
        return self.queue()

    def queue(self) -> tuple[QueuedRun, ...]:
        """What is queued, in the order it will run."""
        with self._lock:
            return tuple(self._queue)

    def clear_queue(self) -> tuple[QueuedRun, ...]:
        """Drop the runs that have not started yet. The one running keeps running."""
        with self._lock:
            self._queue = [item for item in self._queue if item.state != "waiting"]
        return self.queue()

    def _advance(self) -> None:
        """Start the next waiting run, unless one is already going."""
        with self._lock:
            if self._run is not None and self._run.process.poll() is None:
                return
            index = next(
                (position for position, item in enumerate(self._queue) if item.state == "waiting"),
                None,
            )
            if index is None or self._config_path is None or self._experiment_root is None:
                return
            item = self._queue[index]
            command = evaluation_command(
                str(self._config_path),
                item.checkpoint,
                experiment_root=str(self._experiment_root),
                episodes=item.episodes,
                seed=item.seed,
                opponent=item.opponent,
                python=self._python,
            )
            try:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                self._queue[index] = replace(
                    item, state="failed", message=f"the evaluation process could not start: {exc}"
                )
                return
            self._queue[index] = replace(item, state="running", message="starting")
            self._run = _Run(
                process=process,
                progress=EvaluationProgress(
                    state="running",
                    checkpoint=item.checkpoint,
                    total=item.episodes or 0,
                    message=f"evaluating {item.checkpoint}",
                ),
                index=index,
            )
        threading.Thread(
            target=self._read_lines,
            args=(process, self._lines),
            daemon=True,
            name="evaluation-reader",
        ).start()

    def start(
        self,
        config_path: str | Path,
        checkpoint: str,
        *,
        experiment_root: str | Path,
        episodes: int | None = None,
        seed: int | None = None,
        opponent: str | None = None,
        arguments: Sequence[str] | None = None,
    ) -> EvaluationProgress:
        """Run one evaluation now, or refuse because one is already running.

        The run goes ahead of anything already queued, and the entries that are
        waiting keep their place: starting one run does not throw the queue away.
        """
        if not checkpoint.strip():
            raise EvaluationServiceError("select a checkpoint to evaluate")
        if arguments is not None:
            return self._start_with_command(arguments, checkpoint, episodes)
        with self._lock:
            if self._run is not None and self._run.process.poll() is None:
                raise EvaluationServiceError(
                    "an evaluation is already running; cancel it before starting another"
                )
            self._config_path = Path(config_path)
            self._experiment_root = Path(experiment_root)
            self._queue.insert(
                0,
                QueuedRun(
                    checkpoint=checkpoint,
                    episodes=episodes,
                    seed=seed,
                    opponent=(opponent or "").strip() or None,
                ),
            )
        self._advance()
        return self.progress()

    def _start_with_command(
        self, command: Sequence[str], checkpoint: str, episodes: int | None
    ) -> EvaluationProgress:
        """Start a run from a caller's own command line, used by the tests."""
        if not checkpoint.strip():
            raise EvaluationServiceError("select a checkpoint to evaluate")
        with self._lock:
            if self._run is not None and self._run.process.poll() is None:
                raise EvaluationServiceError(
                    "an evaluation is already running; cancel it before starting another"
                )
            index = len(self._queue)
            self._queue.append(
                replace(QueuedRun(checkpoint=checkpoint, episodes=episodes), state="running")
            )
        try:
            process = subprocess.Popen(
                list(command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            with self._lock:
                self._queue[index] = replace(
                    self._queue[index],
                    state="failed",
                    message=f"the evaluation process could not start: {exc}",
                )
            raise EvaluationServiceError(f"the evaluation process could not start: {exc}") from exc
        started = EvaluationProgress(
            state="running",
            checkpoint=checkpoint,
            total=episodes or 0,
            message=f"evaluating {checkpoint}",
        )
        with self._lock:
            self._run = _Run(process=process, progress=started, index=index)
        threading.Thread(
            target=self._read_lines,
            args=(process, self._lines),
            daemon=True,
            name="evaluation-reader",
        ).start()
        return started

    def cancel(self) -> EvaluationProgress:
        """Ask the running evaluation to stop after the episode it is playing."""
        with self._lock:
            run = self._run
            if run is None:
                return EvaluationProgress()
            if run.process.poll() is not None or run.progress.state != "running":
                return run.progress
            run.progress = replace(
                run.progress,
                state="cancelling",
                message="cancelling: the run stops at the end of the episode it is playing",
            )
            process = run.process
        if process.stdin is not None:
            try:
                process.stdin.write(json.dumps({"command": "cancel"}) + "\n")
                process.stdin.flush()
            except (OSError, ValueError) as exc:
                raise EvaluationServiceError(f"the evaluation could not be cancelled: {exc}") from exc
        return self.progress()

    def poll(self) -> EvaluationProgress:
        """Take whatever the process has said since the last call."""
        while True:
            try:
                line = self._lines.get_nowait()
            except Empty:
                break
            if line is None:
                break
            self._apply(line)
        with self._lock:
            run = self._run
            if run is None:
                return EvaluationProgress()
            if run.process.poll() is not None and run.progress.active:
                run.progress = replace(
                    run.progress,
                    state="failed",
                    message=(
                        "the evaluation process ended without a result "
                        f"(exit code {run.process.returncode})"
                    ),
                )
            finished = not run.progress.active
            if finished:
                self._record(run.index, run.progress)
                self._run = None
            progress = run.progress
        if finished:
            self._advance()
            with self._lock:
                following = self._run
            if following is not None:
                return following.progress
        return progress

    def _record(self, index: int, progress: EvaluationProgress) -> None:
        """Write what became of one queued run into the queue itself."""
        if not 0 <= index < len(self._queue):
            return
        self._queue[index] = replace(
            self._queue[index], state=progress.state, message=progress.message
        )

    def close(self) -> None:
        with self._lock:
            run, self._run = self._run, None
        if run is None:
            return
        if run.process.poll() is None:
            run.process.terminate()
        for stream in (run.process.stdin, run.process.stdout, run.process.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()

    # -- what the process says --------------------------------------------

    def _read_lines(self, process: subprocess.Popen[str], lines: Queue[str | None]) -> None:
        try:
            assert process.stdout is not None
            for line in process.stdout:
                lines.put(line)
        except Exception:  # a closed stream is how the process says goodbye
            pass
        finally:
            lines.put(None)

    def _apply(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            event = json.loads(line)
        except ValueError:
            return  # something else printed on the stream; the process's own events follow
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        with self._lock:
            run = self._run
            if run is None:
                return
            progress = run.progress
            if kind == "evaluation_started":
                run.progress = replace(
                    progress, total=int(event.get("episodes") or progress.total), state="running"
                )
            elif kind == "evaluation_progress":
                run.progress = replace(
                    progress,
                    completed=int(event.get("episodes_done") or 0),
                    total=int(event.get("episodes_total") or progress.total),
                    average_return=_number(event.get("average_return")),
                    win_rate=_number(event.get("win_rate")),
                )
            elif kind == "evaluation_finished":
                result = event.get("result")
                metrics = result.get("metrics") if isinstance(result, dict) else None
                metrics = metrics if isinstance(metrics, dict) else {}
                episodes = int(metrics.get("episodes") or progress.completed)
                run.progress = replace(
                    progress,
                    state="finished",
                    completed=episodes,
                    total=episodes or progress.total,
                    average_return=_number(metrics.get("average_return")),
                    win_rate=_number(metrics.get("win_rate")),
                    message=f"finished: {progress.checkpoint} recorded",
                )
            elif kind == "evaluation_cancelled":
                run.progress = replace(
                    progress,
                    state="cancelled",
                    message=str(event.get("message") or "the evaluation was cancelled"),
                )
            elif kind == "evaluation_error":
                run.progress = replace(
                    progress,
                    state="failed",
                    message=str(event.get("message") or "the evaluation failed"),
                )


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
