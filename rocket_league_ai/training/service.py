"""The training worker as a process: protocol v2 commands in, events out.

The trainer is the loop and the backend is the learning; this is the plumbing
that lets the supervisor drive one and watch the other. A command arrives as one
JSON line, the trainer is asked to do it, and every event the trainer raises
leaves as one JSON line. Nothing here invents a state or a number.

A run is advanced one iteration at a time so a command that arrives during
training is handled at the next boundary instead of after the whole run.
"""

from __future__ import annotations

import queue
import sys
import threading
from typing import TextIO

from rocket_league_ai.communication.messages import Message, MessageError, decode, encode
from rocket_league_ai.training.trainer import Trainer, TrainerError, TrainerState

#: Commands this process acts on. Anything else is reported, not silently dropped.
HANDLED = frozenset(
    {
        "start_training",
        "pause_training",
        "resume_training",
        "stop_training",
        "save_checkpoint",
        "request_metrics",
    }
)


def _read_commands(input_stream: TextIO, commands: queue.Queue[Message | None]) -> None:
    try:
        for line in input_stream:
            line = line.strip()
            if not line:
                continue
            try:
                commands.put(decode(line))
            except MessageError as exc:
                commands.put(Message(type="__invalid__", payload={"error": str(exc)}))
    finally:
        commands.put(None)


class TrainerService:
    """Turns protocol v2 commands into trainer calls and trainer events."""

    def __init__(self, trainer: Trainer, write: TextIO) -> None:
        self._trainer = trainer
        self._write = write

    # -- one message ------------------------------------------------------

    def handle(self, message: Message) -> bool:
        """Act on one message. Returns False when the process should stop."""
        if message.type == "__invalid__":
            self._emit("error", {"message": str(message.payload.get("error", "invalid message")), "source": "protocol"})
            return True
        if message.type not in HANDLED:
            self._emit(
                "log",
                {
                    "level": "warning",
                    "source": "trainer",
                    "message": f"{message.type} is not handled by the training worker",
                },
            )
            return True
        if not message.is_command:
            self._emit(
                "log",
                {"level": "warning", "source": "trainer", "message": f"{message.type} is an event, not a command"},
            )
            return True

        try:
            if message.type == "start_training":
                self._trainer.start()
            elif message.type == "pause_training":
                self._trainer.pause()
            elif message.type == "resume_training":
                self._trainer.resume()
            elif message.type == "stop_training":
                self._trainer.stop()
            elif message.type == "save_checkpoint":
                self._trainer.save(str(message.payload.get("note", "")), explicit=True)
            elif message.type == "request_metrics":
                self._report_metrics()
        except TrainerError as exc:
            self._emit("error", {"message": str(exc), "source": "trainer"})
        return True

    # -- the loop ---------------------------------------------------------

    def run(self, input_stream: TextIO | None = None) -> int:
        """Read commands until the stream closes.

        A stop command ends the run, not the process: the worker keeps reading,
        so the supervisor can start another run on the same worker, and the
        process only exits when its input closes.
        """
        input_stream = input_stream or sys.stdin
        commands: queue.Queue[Message | None] = queue.Queue()
        threading.Thread(target=_read_commands, args=(input_stream, commands), daemon=True).start()

        try:
            return self._loop(commands)
        finally:
            # However the loop ends, the backend's processes are closed here. A
            # worker that exits without this leaves environments stepping with
            # nothing left to read their output.
            self._trainer.close()

    def _loop(self, commands: queue.Queue[Message | None]) -> int:
        self._emit("status", {"status": self._trainer.state.value, "detail": self._trainer.detail})
        stream_open = True
        while True:
            # One iteration per pass, so a command waiting in the queue is acted
            # on at the next boundary instead of after the whole run.
            if self._trainer.state is TrainerState.RUNNING:
                self._trainer.run(max_iterations=1)
            if not stream_open:
                if self._trainer.state is not TrainerState.RUNNING:
                    break
                continue
            try:
                message = commands.get_nowait() if self._trainer.state is TrainerState.RUNNING else commands.get()
            except queue.Empty:
                continue
            if message is None:
                # The pipe closed, which is what a dead supervisor looks like
                # from here. A run in progress is stopped and saved rather than
                # left stepping environments nobody can see.
                stream_open = False
                if self._trainer.state is TrainerState.RUNNING:
                    self._trainer.stop()
                    self._trainer.save("supervisor went away")
                break
            if not self.handle(message):
                break
        return 0

    # -- internals --------------------------------------------------------

    def _report_metrics(self) -> None:
        """Send what has actually been recorded, and nothing more."""
        samples = self._trainer.metrics.samples
        payload: dict[str, float] = {}
        if samples:
            latest = samples[-1]
            payload = dict(latest.values)
            payload["iteration"] = float(latest.iteration)
        self._emit("metrics", {"metrics": payload})

    def _emit(self, message_type: str, payload: dict) -> None:
        self._write.write(encode(message_type, payload))
        self._write.flush()


def main(trainer: Trainer, input_stream: TextIO | None = None, output_stream: TextIO | None = None) -> int:
    """Entry point used once a backend can be built from the configuration."""
    output_stream = output_stream or sys.stdout
    return TrainerService(trainer, output_stream).run(input_stream)
