"""The GUI's handle on the observer process.

The page never sees a process: it asks this service for a status and sends it
start/stop/speed requests. Starting the observer starts a separate process, so
nothing here can disturb the training worker.
"""

from __future__ import annotations

import contextlib
import queue
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Sequence
from pathlib import Path

from rocket_league_ai.communication.observer_protocol import (
    ObserverProtocolError,
    SetObserverSpeed,
    StartObserver,
    StopObserver,
    decode_status,
    encode_command,
)
from rocket_league_ai.integrations.rlviser import RLViserUnavailable, find_binary, missing_binary_message
from rocket_league_ai.observer.models import (
    ObserverState,
    ObserverStatus,
    ViewerAvailability,
    ViewerStatus,
)
from rocket_league_ai.observer.snapshot import CheckpointError, checkpoints_directory, read_latest_id

NO_EXPERIMENT_MESSAGE = (
    "No experiment is open. Start the app with --experiment <path to an experiment directory> "
    "so the observer knows which published checkpoints to watch."
)


class ObserverProcessService:
    """A dashboard-style source for the viewer page."""

    live_updates = True

    def __init__(
        self,
        *,
        experiment_root: str | Path | None = None,
        process_arguments: Sequence[str] | None = None,
        max_line_characters: int = 1 << 20,
    ) -> None:
        self.experiment_root = Path(experiment_root).expanduser().resolve() if experiment_root else None
        self._arguments = list(process_arguments or ())
        self.max_line_characters = max_line_characters
        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._status: ObserverStatus | None = None
        self._error: str | None = None
        self._stderr: deque[str] = deque(maxlen=20)
        self._outbox: queue.Queue[str | None] = queue.Queue(maxsize=64)
        self._speed = 1.0
        self._closed = False

    # -- status -----------------------------------------------------------------
    def status(self) -> ViewerStatus:
        if self.experiment_root is None:
            return ViewerStatus(availability=ViewerAvailability.NO_EXPERIMENT, message=NO_EXPERIMENT_MESSAGE)
        latest = self._latest_checkpoint()
        binary, hint = self._rlviser_hint()
        with self._lock:
            process = self._process
            status = self._status
            error = self._error
        experiment = str(self.experiment_root)

        if process is None:
            return ViewerStatus(
                availability=ViewerAvailability.IDLE,
                message=self._idle_message(latest),
                experiment=experiment,
                observer=status,
                latest_checkpoint=latest,
                rlviser_binary=binary,
                rlviser_hint=hint,
            )
        exit_code = process.poll()
        if exit_code is not None and error is None:
            error = self._exit_message(exit_code)
        if error is not None:
            return ViewerStatus(
                availability=ViewerAvailability.FAILED,
                message=error,
                experiment=experiment,
                observer=status,
                latest_checkpoint=latest,
                rlviser_binary=binary,
                rlviser_hint=hint,
            )
        if status is None:
            return ViewerStatus(
                availability=ViewerAvailability.IDLE,
                message="The observer process is starting.",
                experiment=experiment,
                latest_checkpoint=latest,
                rlviser_binary=binary,
                rlviser_hint=hint,
            )
        availability = (
            ViewerAvailability.RUNNING
            if status.state is ObserverState.RUNNING
            else ViewerAvailability.FAILED
            if status.state is ObserverState.FAILED
            else ViewerAvailability.IDLE
        )
        return ViewerStatus(
            availability=availability,
            message=status.message,
            experiment=experiment,
            observer=status,
            latest_checkpoint=latest,
            rlviser_binary=binary,
            rlviser_hint=hint,
        )

    def _latest_checkpoint(self) -> str | None:
        if self.experiment_root is None:
            return None
        try:
            return read_latest_id(checkpoints_directory(self.experiment_root))
        except CheckpointError:
            return None

    def _rlviser_hint(self) -> tuple[str | None, str]:
        try:
            binary = find_binary()
        except RLViserUnavailable as exc:
            return None, str(exc)
        if binary is None:
            return None, missing_binary_message()
        return str(binary), ""

    def _idle_message(self, latest: str | None) -> str:
        if latest is None:
            return (
                "No checkpoint has been published in this experiment yet. The observer can only watch a "
                "snapshot that training has published."
            )
        return f"The observer is not running. It will watch the newest published checkpoint ({latest})."

    def _exit_message(self, exit_code: int) -> str:
        tail = " | ".join(line.strip() for line in self._stderr if line.strip())
        message = f"The observer process exited with code {exit_code}"
        if tail:
            message += f": {tail}"
        return message

    # -- commands ---------------------------------------------------------------
    def start(self, checkpoint: str | None = None) -> None:
        if self.experiment_root is None:
            raise RuntimeError(NO_EXPERIMENT_MESSAGE)
        self._ensure_process()
        self._send(StartObserver(checkpoint=checkpoint, playback_speed=self._speed))

    def set_experiment_root(self, root: str | Path | None) -> None:
        """Watch a different experiment, stopping a run that watches the old one.

        The observer plays one experiment's checkpoints, so a run of the old one has to
        end before the new one can be watched; leaving it running would report numbers
        for a checkpoint nobody is looking at.
        """
        resolved = Path(root).expanduser().resolve() if root else None
        with self._lock:
            running = self._process is not None
        if running:
            self.stop()
        self.experiment_root = resolved
        with self._lock:
            self._status = None
            self._error = None

    def stop(self) -> None:
        if self._process is None:
            return
        self._send(StopObserver())

    def set_speed(self, speed: float) -> None:
        self._speed = float(speed)
        if self._process is None:
            return
        self._send(SetObserverSpeed(playback_speed=float(speed)))

    def _ensure_process(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("the observer service is closed")
            if self._process is not None and self._process.poll() is None:
                return
            command = [
                sys.executable,
                "-m",
                "rocket_league_ai.observer",
                "--experiment",
                str(self.experiment_root),
                *self._arguments,
            ]
            try:
                self._process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    bufsize=1,
                )
            except OSError as exc:
                raise RuntimeError(f"the observer process could not be started: {exc}") from exc
            self._error = None
            self._status = None
        assert self._process is not None
        threading.Thread(target=self._read_stdout, args=(self._process,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self._process,), daemon=True).start()
        threading.Thread(target=self._write_commands, args=(self._process,), daemon=True).start()

    def _send(self, command: object) -> None:
        with self._lock:
            error = self._error
        if error is not None:
            raise RuntimeError(error)
        try:
            self._outbox.put_nowait(encode_command(command))  # type: ignore[arg-type]
        except queue.Full as exc:
            raise RuntimeError("the observer command queue is full") from exc

    # -- process plumbing -------------------------------------------------------
    def _read_stdout(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        try:
            for raw_line in process.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                if len(line) > self.max_line_characters:
                    self._set_error(f"observer protocol error: message exceeded {self.max_line_characters} characters")
                    continue
                try:
                    status = decode_status(line)
                except ObserverProtocolError as exc:
                    self._set_error(f"observer protocol error: {exc}")
                    continue
                with self._lock:
                    self._status = status
                    self._speed = status.playback_speed
        except Exception as exc:  # a dead reader must not freeze the page silently
            self._set_error(f"observer output could not be read: {exc}")

    def _read_stderr(self, process: subprocess.Popen[str]) -> None:
        assert process.stderr is not None
        try:
            for line in process.stderr:
                self._stderr.append(line)
        except Exception:
            return

    def _write_commands(self, process: subprocess.Popen[str]) -> None:
        assert process.stdin is not None
        while True:
            payload = self._outbox.get()
            if payload is None:
                return
            try:
                process.stdin.write(payload)
                process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                self._set_error(f"the observer process did not accept a command: {exc}")
                return

    def _set_error(self, message: str) -> None:
        with self._lock:
            if self._error is None:
                self._error = message

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            process = self._process
        if process is None:
            return
        with contextlib.suppress(queue.Full):
            self._outbox.put_nowait(None)
        if process.stdin is not None:
            with contextlib.suppress(OSError):
                process.stdin.close()
        if process.poll() is None:
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=2.0)
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
