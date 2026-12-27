"""The supervisor's handle on one worker process.

A worker is a process that speaks protocol v2 on its stdin and stdout. The
supervisor has to be able to start it, ask it things, read what it says, notice
when it has exited, and stop it - including after it has finished a run on its
own, which is a normal end and not a failure to report as one.

The transport is separate from the handle so the handle can be tested without
spawning anything.
"""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Sequence
from typing import Any, Literal, Protocol, TextIO

from rocket_league_ai.communication.messages import Message, MessageError, decode, encode
from rocket_league_ai.communication.protocol import ProtocolError
from rocket_league_ai.supervisor.evaluation_bridge import EvaluationBridge
from rocket_league_ai.supervisor.worker_bridge import WorkerBridge


class TransportError(RuntimeError):
    """The worker cannot be reached."""


class Transport(Protocol):
    """What a worker handle needs from whatever is carrying the messages."""

    def write_line(self, line: str) -> None: ...

    def read_lines(self) -> list[str]:
        """Every line that has arrived since the last call, without blocking."""

    def poll(self) -> int | None:
        """The exit code, or None while it is still running."""

    def terminate(self) -> None: ...


class ProcessTransport:
    """A real worker process, with a reader thread so reading never blocks.

    The worker starts in its own session, because a training worker spawns the
    environment processes and they have to go when it goes. Stopping only the
    worker would leave those children behind, still holding their shared memory
    and still stepping, which is worse than a slow shutdown.
    """

    def __init__(self, command: Sequence[str], *, cwd: str | None = None) -> None:
        try:
            self._process = subprocess.Popen(
                list(command),
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except OSError as exc:
            raise TransportError(f"the worker could not be started: {exc}") from exc
        self._lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._read, args=(self._process.stdout,), daemon=True).start()
        threading.Thread(target=self._drain_errors, args=(self._process.stderr,), daemon=True).start()

    def _read(self, stream: TextIO | None) -> None:
        if stream is None:
            return
        for line in stream:
            self._lines.put(line)
        self._lines.put(None)

    def _drain_errors(self, stream: TextIO | None) -> None:
        # The worker writes diagnostics to stderr; reading it keeps the pipe from
        # filling and blocking the worker, which would look like a hang.
        if stream is None:
            return
        for _ in stream:
            pass

    def write_line(self, line: str) -> None:
        if self._process.stdin is None:
            raise TransportError("the worker has no stdin")
        try:
            self._process.stdin.write(line)
            self._process.stdin.flush()
        except (OSError, ValueError) as exc:
            raise TransportError(f"the worker is not accepting messages: {exc}") from exc

    def read_lines(self) -> list[str]:
        lines: list[str] = []
        while True:
            try:
                line = self._lines.get_nowait()
            except queue.Empty:
                return lines
            if line is None:
                return lines
            lines.append(line)

    def poll(self) -> int | None:
        return self._process.poll()

    def _signal_group(self, number: int) -> None:
        """Signal the worker's whole session, so its children go with it."""
        try:
            os.killpg(os.getpgid(self._process.pid), number)
        except (ProcessLookupError, PermissionError):
            # Already gone, which is the outcome the caller wanted.
            return

    def close_input(self) -> None:
        """Close the worker's stdin, which is how it is asked to stop.

        The worker reads commands from stdin. Closing it gives the worker an
        EOF, and it stops its run, saves, closes its environments and exits on
        its own terms, which is the only way its children are cleaned up.
        """
        stream = self._process.stdin
        if stream is None or stream.closed:
            return
        try:
            stream.close()
        except OSError:
            return

    def terminate(self, timeout: float = 5.0) -> None:
        """Stop the worker: ask first, then insist.

        Closing stdin is the ask, and it works on every platform because the
        worker's own shutdown is what takes its environment processes with it.
        Only if the worker does not go in time is it signalled, and on Windows
        that is TerminateProcess, which runs no shutdown at all - so a worker
        that has to be killed there does leave its children behind.
        """
        if self._process.poll() is not None:
            return
        self.close_input()
        if self._wait_for_exit(timeout):
            return
        if os.name == "nt" or not hasattr(os, "killpg"):
            self._process.terminate()
            if self._wait_for_exit(timeout):
                return
            self._process.kill()
            self._wait_for_exit(timeout)
            return
        self._signal_group(signal.SIGTERM)
        if self._wait_for_exit(timeout):
            return
        self._signal_group(signal.SIGKILL)
        # A process that ignores SIGKILL is out of our hands; poll() keeps
        # reporting it as running rather than this pretending it stopped.
        self._wait_for_exit(timeout)

    def _wait_for_exit(self, timeout: float = 5.0) -> bool:
        """Wait for the worker to go. True when it did, False when it did not."""
        try:
            self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return True

#: Which protocol a worker speaks: the supervisor's own, the training worker's, or an
#: evaluation process's own event set.
Dialect = Literal["supervisor", "worker", "evaluation"]


class WorkerProcess:
    """One worker: what it said, what state it is in, and how to stop it."""

    def __init__(
        self,
        transport: Transport,
        *,
        name: str = "trainer",
        dialect: Dialect = "supervisor",
    ) -> None:
        self._transport = transport
        self._bridge: Any = EvaluationBridge() if dialect == "evaluation" else WorkerBridge()
        # Which protocol this worker speaks: "supervisor" is version 2, "worker"
        # is the training worker's version 1, read and written through the bridge.
        self.dialect = dialect
        self.name = name
        self._events: list[Message] = []
        self._exit_code: int | None = None
        self._stopped = False
        self._exit_noticed = False

    # -- what the supervisor asks -----------------------------------------

    @property
    def running(self) -> bool:
        self._notice_exit()
        return self._exit_code is None

    @property
    def stopped(self) -> bool:
        """Whether this handle asked the worker to stop."""
        return self._stopped

    @property
    def exit_code(self) -> int | None:
        self._notice_exit()
        return self._exit_code

    def _notice_exit(self) -> None:
        """Record an exit, and read once more so its last words are not lost."""
        if self._exit_noticed:
            return
        code = self._transport.poll()
        if code is None:
            return
        self._exit_code = code
        self._exit_noticed = True
        self._collect()

    def record_error(self, message: str, *, source: str | None = None) -> None:
        """Put a problem in this worker's log stream, where a person will see it."""
        self._events.append(
            Message(type="log", payload={"level": "error", "source": source or self.name, "message": message})
        )

    def send(self, message_type: str, payload: dict | None = None, *, request_id: str | None = None) -> None:
        """Ask the worker to do something, in the dialect that worker speaks."""
        if self.dialect in ("worker", "evaluation"):
            self._transport.write_line(self._bridge.command(message_type, payload, request_id))
            return
        self._transport.write_line(encode(message_type, payload, request_id))

    def read(self) -> list[Message]:
        """Collect everything the worker has said since the last read.

        A worker that breaks the protocol is reported as a log event with level
        error and this worker's name as its source, so it lands in the log panel
        where a person will see it, rather than as an error event that would
        suggest the run itself failed.
        """
        self._collect()
        return self.drain()

    def _collect(self) -> None:
        for line in self._transport.read_lines():
            line = line.strip()
            if not line:
                continue
            try:
                if self.dialect in ("worker", "evaluation"):
                    self._events.extend(decode(event) for event in self._bridge.events(line))
                else:
                    self._events.append(decode(line))
            except (MessageError, ProtocolError) as exc:
                # A worker that breaks the protocol is reported, not trusted and
                # not silently dropped.
                self._events.append(
                    Message(type="log", payload={"level": "error", "source": self.name, "message": str(exc)})
                )

    def drain(self) -> list[Message]:
        events, self._events = self._events, []
        return events

    def stop(self) -> None:
        """Stop the worker and its children, and record that the exit was asked for."""
        if self._stopped:
            return
        self._stopped = True
        self._transport.terminate()
        self._notice_exit()

    def wait_for_exit(self, timeout: float = 5.0) -> int | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            code = self._transport.poll()
            if code is not None:
                self._exit_code = code
                return code
            time.sleep(0.05)
        return None
