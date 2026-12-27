"""The supervisor's handle on one worker process.

A worker is a process that speaks protocol v2 on its stdin and stdout. The
supervisor has to be able to start it, ask it things, read what it says, notice
when it has exited, and stop it - including after it has finished a run on its
own, which is a normal end and not a failure to report as one.

The transport is separate from the handle so the handle can be tested without
spawning anything.
"""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from collections.abc import Sequence
from typing import Protocol, TextIO

from rocket_league_ai.communication.messages import Message, MessageError, decode, encode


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
    """A real worker process, with a reader thread so reading never blocks."""

    def __init__(self, command: Sequence[str], *, cwd: str | None = None) -> None:
        self._process = subprocess.Popen(
            list(command),
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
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
        except (BrokenPipeError, ValueError) as exc:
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

    def terminate(self) -> None:
        if self._process.poll() is not None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=5)


class WorkerProcess:
    """One worker: what it said, what state it is in, and how to stop it."""

    def __init__(self, transport: Transport, *, name: str = "trainer") -> None:
        self._transport = transport
        self.name = name
        self._events: list[Message] = []
        self._exit_code: int | None = None
        self._stopped = False

    # -- what the supervisor asks -----------------------------------------

    @property
    def running(self) -> bool:
        if self._exit_code is not None:
            return False
        self._exit_code = self._transport.poll()
        return self._exit_code is None

    @property
    def exit_code(self) -> int | None:
        self._exit_code = self._transport.poll()
        return self._exit_code

    def send(self, message_type: str, payload: dict | None = None, *, request_id: str | None = None) -> None:
        """Ask the worker to do something, as one protocol v2 line."""
        self._transport.write_line(encode(message_type, payload, request_id))

    def read(self) -> list[Message]:
        """Collect everything the worker has said since the last read."""
        for line in self._transport.read_lines():
            line = line.strip()
            if not line:
                continue
            try:
                self._events.append(decode(line))
            except MessageError as exc:
                # A worker that breaks the protocol is reported, not trusted and
                # not silently dropped.
                self._events.append(
                    Message(type="log", payload={"level": "error", "source": self.name, "message": str(exc)})
                )
        return self.drain()

    def drain(self) -> list[Message]:
        events, self._events = self._events, []
        return events

    def stop(self) -> None:
        """Stop the worker, and record that the exit was asked for."""
        if self._stopped:
            return
        self._stopped = True
        self._transport.terminate()
        self._exit_code = self._transport.poll()

    def wait_for_exit(self, timeout: float = 5.0) -> int | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            code = self._transport.poll()
            if code is not None:
                self._exit_code = code
                return code
            time.sleep(0.05)
        return None
