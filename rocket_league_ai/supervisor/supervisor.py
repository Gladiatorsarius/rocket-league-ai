"""The supervisor: the one process the GUI talks to, and the workers it owns.

The supervisor is its own process, never a thread inside the GUI. It owns
worker processes, so its lifetime has to be independent of any window: a Qt
thread that owns processes is a thread whose exit kills them, and a worker
started from one can be signalled the moment that thread ends.

It starts workers, passes commands to them, collects what they say, and makes
sure that when it stops - by request or by a terminal interrupt - every worker
it owns stops with it. A worker left behind would still be stepping
environments nobody can see or stop.
"""

from __future__ import annotations

import contextlib
import signal
from collections.abc import Callable, Sequence
from types import FrameType

from rocket_league_ai.communication.messages import Message
from rocket_league_ai.supervisor.process import (
    Dialect,
    ProcessTransport,
    TransportError,
    WorkerProcess,
)
from rocket_league_ai.supervisor.worker_bridge import UnsupportedCommand


class Supervisor:
    """Owns the workers and the conversation with the GUI."""

    def __init__(self) -> None:
        self._workers: dict[str, WorkerProcess] = {}
        self._stopping = False

    # -- lifecycle --------------------------------------------------------

    def start(
        self,
        name: str,
        command: Sequence[str],
        *,
        cwd: str | None = None,
        dialect: Dialect = "supervisor",
    ) -> WorkerProcess:
        """Start a worker process under this supervisor."""
        if self._stopping:
            raise TransportError("the supervisor is stopping; start a new one to run workers")
        if name in self._workers and self._workers[name].running:
            raise TransportError(f"a worker named {name!r} is already running")
        worker = WorkerProcess(ProcessTransport(command, cwd=cwd), name=name, dialect=dialect)
        self._workers[name] = worker
        return worker

    def start_training(
        self,
        name: str,
        config_path: str,
        *,
        runs_folder: str,
        processes: int,
        iterations: int,
        save_every: int | None = None,
        cwd: str | None = None,
    ) -> WorkerProcess:
        """Start a real training run as a worker under this supervisor."""
        from rocket_league_ai.training.command import worker_command

        command = worker_command(
            config_path,
            runs_folder=runs_folder,
            processes=processes,
            iterations=iterations,
            save_every=save_every,
        )
        return self.start(name, command, cwd=cwd, dialect="worker")

    def start_evaluation(
        self,
        name: str,
        config_path: str,
        checkpoint: str,
        *,
        experiment_root: str | None = None,
        episodes: int | None = None,
        seed: int | None = None,
        opponent: str | None = None,
        cwd: str | None = None,
    ) -> WorkerProcess:
        """Evaluate one checkpoint in its own process under this supervisor."""
        from rocket_league_ai.evaluation.command import evaluation_command

        command = evaluation_command(
            config_path,
            checkpoint,
            experiment_root=experiment_root,
            episodes=episodes,
            seed=seed,
            opponent=opponent,
        )
        return self.start(name, command, cwd=cwd, dialect="evaluation")

    def cancel_evaluation(self, name: str = "evaluation") -> None:
        """Ask an evaluation process to stop at the end of the episode it is playing."""
        self.send(name, "cancel_evaluation")

    def attach(self, name: str, worker: WorkerProcess) -> None:
        """Take ownership of a worker handle, so a caller can hand one over."""
        if self._stopping:
            raise TransportError("the supervisor is stopping; attach to a new one")
        if name in self._workers and self._workers[name].running:
            raise TransportError(f"a worker named {name!r} is already running")
        self._workers[name] = worker

    def worker(self, name: str) -> WorkerProcess:
        try:
            return self._workers[name]
        except KeyError:
            raise TransportError(f"no worker named {name!r}") from None

    def running(self) -> dict[str, bool]:
        return {name: worker.running for name, worker in self._workers.items()}

    def stop_all(self) -> None:
        """Stop every worker this supervisor owns.

        One worker that refuses to stop must not leave the others running, so
        each stop is guarded and the failures are raised together at the end.
        """
        self._stopping = True
        failures: list[str] = []
        for name, worker in self._workers.items():
            try:
                worker.stop()
            except Exception as exc:  # a stuck worker must not strand the rest
                failures.append(f"{name}: {exc}")
        if failures:
            raise TransportError("could not stop " + "; ".join(failures))

    @property
    def stopping(self) -> bool:
        return self._stopping

    def __enter__(self) -> Supervisor:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop_all()

    # -- the conversation -------------------------------------------------

    def send(
        self,
        name: str,
        message_type: str,
        payload: dict | None = None,
        *,
        request_id: str | None = None,
    ) -> None:
        worker = self.worker(name)
        try:
            worker.send(message_type, payload, request_id=request_id)
        except UnsupportedCommand as exc:
            # A worker that cannot be asked this says so, instead of the caller
            # crashing or the command disappearing.
            worker.record_error(str(exc))

    def poll(self) -> list[Message]:
        """Everything every worker has said since the last poll."""
        events: list[Message] = []
        for worker in self._workers.values():
            events.extend(worker.read())
        return events

    # -- the interrupt path ----------------------------------------------

    def install_signal_handlers(self) -> None:
        """Stop the workers on an interrupt, then let it end the process.

        A worker runs in its own session, so the interrupt that reaches this
        process does not reach them. Without this, Ctrl-C leaves them running.
        """

        def handler(signum: int, _frame: FrameType | None) -> None:
            self.stop_all()
            signal.signal(signum, signal.SIG_DFL)
            raise KeyboardInterrupt

        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, handler)


def run_supervised(supervisor: Supervisor, body: Callable[[], int]) -> int:
    """Run the supervisor's main body, with interrupts stopping workers first."""
    supervisor.install_signal_handlers()
    try:
        return body()
    except KeyboardInterrupt:
        return 130
    finally:
        # A failed stop must not replace the reason we are here.
        with contextlib.suppress(Exception):
            supervisor.stop_all()
