"""The observer process.

    uv run python -m rocket_league_ai.observer --experiment experiments/my-run

The process speaks the observer messages of the protocol on stdin/stdout and
plays a published snapshot in its own RocketSim environment. Because it is a
separate process, closing or killing it cannot touch training: the only thing it
shares with the trainer is the experiment directory, and it only reads from it.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import TextIO

from rocket_league_ai.communication.observer_protocol import (
    ObserverProtocolError,
    SetObserverSpeed,
    StartObserver,
    StopObserver,
    decode_command,
    encode_status,
)
from rocket_league_ai.observer.models import ObserverState, ObserverStatus
from rocket_league_ai.observer.observer import Observer, ObserverError, ObserverSettings

#: How often an unchanged status is still repeated, so a supervisor sees a heartbeat.
STATUS_INTERVAL = 0.5

_NO_COMMAND = object()


def _read_commands(input_stream: TextIO, commands: queue.Queue[object]) -> None:
    try:
        for line in input_stream:
            line = line.strip()
            if not line:
                continue
            try:
                commands.put(decode_command(line))
            except ObserverProtocolError as exc:
                print(f"observer protocol error: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:  # a broken reader must not hang the observer
        print(f"observer input error: {exc}", file=sys.stderr, flush=True)
    finally:
        commands.put(None)


class ObserverProcess:
    """The observer's command loop, testable without a terminal."""

    def __init__(
        self,
        settings: ObserverSettings,
        input_stream: TextIO,
        output_stream: TextIO,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self._input = input_stream
        self._output = output_stream
        self._clock = clock
        self._observer: Observer | None = None
        self._status = ObserverStatus(state=ObserverState.IDLE, message="The observer has not started.")
        self._last_emit = 0.0
        self._speed = settings.playback_speed

    def run(self) -> int:
        commands: queue.Queue[object] = queue.Queue()
        reader = threading.Thread(target=_read_commands, args=(self._input, commands), daemon=True)
        reader.start()
        self._emit(force=True)
        try:
            while True:
                running = self._observer is not None and self._observer.state is ObserverState.RUNNING
                try:
                    command = commands.get(timeout=0.0 if running else 0.5)
                except queue.Empty:
                    command = _NO_COMMAND
                if command is None:
                    break
                if command is not _NO_COMMAND:
                    self._handle(command)
                if self._observer is not None and self._observer.state is ObserverState.RUNNING:
                    self._observer.tick()
                self._emit()
        except KeyboardInterrupt:
            pass
        finally:
            self._close_observer()
        return 0

    # -- commands ---------------------------------------------------------------
    def _handle(self, command: object) -> None:
        if isinstance(command, StartObserver):
            self._start(command)
        elif isinstance(command, StopObserver):
            self._stop()
        elif isinstance(command, SetObserverSpeed):
            self._set_speed(command.playback_speed)

    def _start(self, command: StartObserver) -> None:
        self._close_observer()
        # A checkpoint named in the command wins; otherwise the process keeps the
        # one it was started with, and finally LATEST.
        checkpoint = command.checkpoint if command.checkpoint is not None else self.settings.checkpoint
        settings = replace(self.settings, checkpoint=checkpoint, playback_speed=command.playback_speed)
        observer = Observer(settings)
        try:
            observer.prepare()
        except ObserverError as exc:
            self._observer = None
            self._speed = command.playback_speed
            self._status = replace(
                observer.status(), state=ObserverState.FAILED, message=str(exc), updated_at=None
            )
            self._emit(force=True)
            return
        self._observer = observer
        self._speed = command.playback_speed
        self._status = observer.status()
        self._emit(force=True)

    def _stop(self) -> None:
        if self._observer is not None:
            self._observer.close()
            self._status = self._observer.status()
            self._observer = None
        else:
            self._status = replace(
                self._status, state=ObserverState.STOPPED, message="The observer is stopped."
            )
        self._emit(force=True)

    def _set_speed(self, speed: float) -> None:
        self._speed = speed
        if self._observer is None or self._observer.state is not ObserverState.RUNNING:
            # Remember it for the next start rather than pretending to apply it.
            self._status = replace(
                self._status,
                playback_speed=speed,
                message="The playback speed will apply when the observer starts.",
            )
            self._emit(force=True)
            return
        try:
            self._observer.set_playback_speed(speed)
        except ObserverError as exc:
            self._status = replace(self._observer.status(), message=str(exc))
            self._emit(force=True)
            return
        self._status = self._observer.status()
        self._emit(force=True)

    # -- reporting --------------------------------------------------------------
    def _emit(self, *, force: bool = False) -> None:
        if self._observer is not None:
            self._status = self._observer.status()
        else:
            self._status = replace(self._status, updated_at=None)
        now = self._clock()
        if not force and now - self._last_emit < STATUS_INTERVAL:
            return
        self._last_emit = now
        try:
            self._output.write(encode_status(self._status))
            self._output.flush()
        except (BrokenPipeError, ValueError):
            # Nobody is listening any more; end the run rather than spin.
            raise SystemExit(0) from None

    def _close_observer(self) -> None:
        if self._observer is not None:
            self._observer.close()
            self._observer = None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rocket League AI observer process")
    parser.add_argument("--experiment", required=True, help="experiment directory holding config.json")
    parser.add_argument("--checkpoint", default=None, help="checkpoint id to watch (default: LATEST)")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed, 0.1 to 10")
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="run without RLViser (headless; used by tests and for a quick check)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        settings = ObserverSettings.from_experiment(
            args.experiment,
            checkpoint=args.checkpoint,
            playback_speed=args.speed,
            render=not args.no_render,
        )
    except ObserverError as exc:
        print(f"observer cannot start: {exc}", file=sys.stderr, flush=True)
        return 1
    return ObserverProcess(settings, sys.stdin, sys.stdout).run()


if __name__ == "__main__":
    raise SystemExit(main())
