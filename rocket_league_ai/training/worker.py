from __future__ import annotations

import argparse
import math
import queue
import sys
import threading
import time
from collections.abc import Callable
from typing import Any, TextIO

from rocket_league_ai.communication.protocol import (
    ChartPoint,
    Command,
    ProtocolError,
    StatsUpdate,
    TrainingStats,
    WorkerStatus,
    decode_command,
    encode_stats,
)

#: Environment steps one simulated iteration accounts for, per environment.
STEPS_PER_ITERATION = 208
#: Episodes one simulated iteration completes, across all environments.
EPISODES_PER_ITERATION = 8.4


def _read_commands(input_stream: TextIO, commands: queue.Queue[Command | None]) -> None:
    try:
        for line in input_stream:
            line = line.strip()
            if not line:
                continue
            try:
                commands.put(decode_command(line))
            except ProtocolError as exc:
                print(f"training worker protocol error: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:  # surface reader failure instead of hanging the worker
        print(f"training worker input error: {exc}", file=sys.stderr, flush=True)
    finally:
        commands.put(None)


class TrainingWorker:
    """Simulated training worker used until real RLGym training is connected.

    The reported numbers are consistent with each other: elapsed time is real
    wall-clock time spent running, throughput is total steps over that time, and
    the remaining time is the remaining iterations at the configured interval.
    """

    def __init__(
        self,
        *,
        worker_index: int = 0,
        start_iteration: int = 0,
        target_iterations: int = 2000,
        interval: float = 0.25,
        environments: int = 16,
        initial_elapsed_seconds: float = 0.0,
    ) -> None:
        self._worker_index = worker_index
        self._start_iteration = max(0, start_iteration)
        self._target_iterations = max(self._start_iteration, target_iterations)
        self._interval = max(0.001, interval)
        self._environments = max(1, environments)
        self._initial_elapsed = max(0.0, initial_elapsed_seconds)
        self._iteration = self._start_iteration
        self._elapsed_seconds = self._initial_elapsed
        self._running_since: float | None = None

    def _elapsed(self) -> float:
        if self._running_since is None:
            return self._elapsed_seconds
        return self._elapsed_seconds + (time.monotonic() - self._running_since)

    def _start_clock(self) -> None:
        if self._running_since is None:
            self._running_since = time.monotonic()

    def _stop_clock(self) -> None:
        if self._running_since is not None:
            self._elapsed_seconds += time.monotonic() - self._running_since
            self._running_since = None

    def _restart(self) -> None:
        self._iteration = self._start_iteration
        self._elapsed_seconds = self._initial_elapsed
        self._running_since = None

    def _average_reward(self) -> float:
        span = max(1, self._target_iterations - self._start_iteration)
        progress = min(1.0, max(0.0, (self._iteration - self._start_iteration) / span))
        offset = 0.02 if self._worker_index % 2 == 0 else -0.02
        return 1.84 + 0.28 * progress + offset + 0.04 * math.sin(
            (self._iteration + self._worker_index * 13) / 40.0
        )

    def _stats(self, status: WorkerStatus) -> TrainingStats:
        iteration = self._iteration
        total_steps = iteration * self._environments * STEPS_PER_ITERATION
        total_episodes = int(iteration * EPISODES_PER_ITERATION)
        elapsed = self._elapsed()
        steps_per_second = total_steps / elapsed if elapsed > 0 else 0.0
        remaining = max(0, self._target_iterations - iteration)
        return TrainingStats(
            status=status,
            ppo_iteration=iteration,
            total_environment_steps=total_steps,
            total_episodes=total_episodes,
            elapsed_seconds=elapsed,
            eta_seconds=remaining * self._interval,
            steps_per_second=steps_per_second,
            average_training_reward=self._average_reward(),
            parallel_environments=self._environments,
        )

    def _emit(self, output_stream: TextIO, status: WorkerStatus) -> None:
        stats = self._stats(status)
        update = StatsUpdate(
            stats=stats,
            chart=ChartPoint(iteration=stats.ppo_iteration, average_reward=self._average_reward()),
        )
        output_stream.write(encode_stats(update))
        output_stream.flush()

    def run(self, input_stream: TextIO | None = None, output_stream: TextIO | None = None) -> None:
        input_stream = input_stream or sys.stdin
        output_stream = output_stream or sys.stdout
        commands: queue.Queue[Command | None] = queue.Queue()
        reader = threading.Thread(target=_read_commands, args=(input_stream, commands), daemon=True)
        reader.start()

        self._emit(output_stream, WorkerStatus.STOPPED)
        running = False
        while True:
            try:
                if running:
                    try:
                        command = commands.get(timeout=self._interval)
                    except queue.Empty:
                        self._iteration += 1
                        if self._iteration >= self._target_iterations:
                            self._iteration = self._target_iterations
                            running = False
                            self._stop_clock()
                            self._emit(output_stream, WorkerStatus.COMPLETED)
                        else:
                            self._emit(output_stream, WorkerStatus.RUNNING)
                        continue
                else:
                    command = commands.get()
            except KeyboardInterrupt:
                break

            if command is None:
                break
            if command is Command.START:
                if not running:
                    if self._iteration >= self._target_iterations:
                        self._restart()
                    self._start_clock()
                    running = True
                    self._emit(output_stream, WorkerStatus.RUNNING)
            elif command is Command.STOP:
                if running:
                    running = False
                    self._stop_clock()
                self._emit(output_stream, WorkerStatus.STOPPED)
        self._stop_clock()


class RealTrainingWorker:
    """Drives a real training run and speaks the supervisor's protocol.

    The protocol owns stdout: the library's own printing is already sent to
    stderr by the controller, and so is anything this class has to say. Every
    number it reports is one the run measured; the average reward stays absent
    until the learner has produced one.
    """

    def __init__(
        self,
        trainer: Any,
        *,
        target_iterations: int,
        environment_steps: Callable[[], int],
        average_reward: Callable[[], float | None],
        environments: int,
        total_episodes: Callable[[], int] | None = None,
    ) -> None:
        if target_iterations < 1:
            raise ValueError("target_iterations must be at least 1")
        self._trainer = trainer
        self._target = target_iterations
        self._environment_steps = environment_steps
        self._average_reward = average_reward
        self._environments = environments
        self._total_episodes = total_episodes or (lambda: 0)
        self._started: float | None = None
        self._running_since: float | None = None
        self._ran_for = 0.0

    def _elapsed(self) -> float:
        """Time the run actually spent training, not time spent idle or stopped."""
        if self._running_since is None:
            return self._ran_for
        return self._ran_for + max(0.0, time.monotonic() - self._running_since)

    def _begin(self) -> None:
        if self._running_since is None:
            self._running_since = time.monotonic()

    def _end(self) -> None:
        if self._running_since is not None:
            self._ran_for += max(0.0, time.monotonic() - self._running_since)
            self._running_since = None

    def _stats(self, status: WorkerStatus) -> TrainingStats:
        iteration = self._trainer.iteration
        steps = self._environment_steps()
        elapsed = self._elapsed()
        remaining = max(0, self._target - iteration)
        measured = self._average_reward()
        return TrainingStats(
            status=status,
            ppo_iteration=iteration,
            total_environment_steps=steps,
            total_episodes=self._total_episodes(),
            elapsed_seconds=elapsed,
            # A finished or stopped run has no remaining time to estimate.
            eta_seconds=(remaining * elapsed / iteration) if iteration > 0 and status is WorkerStatus.RUNNING else None,
            steps_per_second=(steps / elapsed) if elapsed > 0 else 0.0,
            average_training_reward=measured,
            parallel_environments=self._environments,
        )

    def _emit(self, output_stream: TextIO, status: WorkerStatus) -> None:
        stats = self._stats(status)
        reward = stats.average_training_reward
        update = StatsUpdate(
            stats=stats,
            # A chart point needs a measured reward; without one there is no point.
            chart=None if reward is None else ChartPoint(iteration=stats.ppo_iteration, average_reward=reward),
        )
        output_stream.write(encode_stats(update))
        output_stream.flush()

    def run(self, input_stream: TextIO | None = None, output_stream: TextIO | None = None) -> None:
        input_stream = input_stream or sys.stdin
        output_stream = output_stream or sys.stdout
        commands: queue.Queue[Command | None] = queue.Queue()
        reader = threading.Thread(target=_read_commands, args=(input_stream, commands), daemon=True)
        reader.start()

        self._emit(output_stream, WorkerStatus.STOPPED)
        running = False
        open_input = True
        while True:
            command: Command | None = None
            have_command = False
            try:
                queued = commands.get_nowait()
            except queue.Empty:
                queued = None
            else:
                if queued is None:
                    # The commands stopped arriving. A run that is going keeps
                    # going; the supervisor ends it with STOP or a signal.
                    open_input = False
                else:
                    command = queued
                    have_command = True

            if running and not have_command:
                self._trainer.run(max_iterations=1)
                if self._trainer.iteration >= self._target:
                    running = False
                    self._end()
                    self._emit(output_stream, WorkerStatus.COMPLETED)
                else:
                    self._emit(output_stream, WorkerStatus.RUNNING)
                continue

            if not running and not have_command:
                if not open_input:
                    break
                try:
                    queued = commands.get(timeout=0.05)
                except queue.Empty:
                    continue
                if queued is None:
                    open_input = False
                    continue
                command = queued

            if command is Command.START and not running:
                if self._started is None:
                    self._started = time.monotonic()
                self._trainer.start()
                self._begin()
                running = True
                self._emit(output_stream, WorkerStatus.RUNNING)
            elif command is Command.STOP:
                if running:
                    running = False
                    self._end()
                    self._trainer.stop()
                self._emit(output_stream, WorkerStatus.STOPPED)
                if not open_input:
                    break


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rocket League AI simulated training worker")
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--start-iteration", type=int, default=0)
    parser.add_argument("--target-iterations", type=int, default=2000)
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("--environments", type=int, default=16)
    parser.add_argument("--initial-elapsed", type=float, default=0.0)
    parser.add_argument("--real", action="store_true", help="drive a real run instead of the simulated one")
    parser.add_argument("--config", default=None, help="the experiment's config.json (with --real)")
    parser.add_argument("--runs", default="runs", help="folder the run writes its checkpoints under")
    parser.add_argument("--processes", type=int, default=1, help="environment processes")
    parser.add_argument("--save-every", type=int, default=None, help="checkpoint cadence in iterations")
    return parser.parse_args(argv)


def _average_reward(trainer: Any) -> float | None:
    """The run's measured average reward, or None when it has not measured one."""
    for name in trainer.metrics.names():
        if "average reward" in name.lower():
            return trainer.metrics.summary(name).last
    return None


def _run_real(args: argparse.Namespace) -> int:
    from rocket_league_ai.config.io import ConfigError, load_config
    from rocket_league_ai.training.session import RunError, open_run
    from rocket_league_ai.training.trainer import Trainer
    from rocket_league_ai.training.writer import RunCheckpointWriter, architecture_of

    if not args.config:
        print("--real needs --config", file=sys.stderr, flush=True)
        return 2
    try:
        experiment = load_config(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr, flush=True)
        return 2
    issues = experiment.issues()
    if issues:
        print(f"{args.config} cannot be trained yet: {'; '.join(issues)}", file=sys.stderr, flush=True)
        return 2

    try:
        parts = open_run(experiment, runs_folder=args.runs, processes=args.processes, render=False)
    except RunError as exc:
        print(f"the run could not start: {exc}", file=sys.stderr, flush=True)
        return 1

    save_every = experiment.checkpoints.every_iterations if args.save_every is None else args.save_every
    writer = (
        RunCheckpointWriter(
            parts.controller,
            experiment=experiment.name,
            architecture=architecture_of(experiment, parts.spaces),
            environment_steps=lambda: parts.controller.cumulative_timesteps,
        )
        if save_every
        else None
    )
    trainer = Trainer(
        parts.backend,
        target_iterations=args.target_iterations,
        save_checkpoint=writer,
        save_every=save_every,
    )
    worker = RealTrainingWorker(
        trainer,
        target_iterations=args.target_iterations,
        environment_steps=lambda: parts.controller.cumulative_timesteps,
        average_reward=lambda: _average_reward(trainer),
        environments=args.processes,
        total_episodes=lambda: parts.backend.episodes,
    )
    try:
        worker.run()
    finally:
        parts.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.real:
        try:
            return _run_real(args)
        except Exception as exc:
            print(f"training worker failed: {exc}", file=sys.stderr, flush=True)
            return 1
    worker = TrainingWorker(
        worker_index=args.worker_index,
        start_iteration=args.start_iteration,
        target_iterations=args.target_iterations,
        interval=args.interval,
        environments=args.environments,
        initial_elapsed_seconds=args.initial_elapsed,
    )
    try:
        worker.run()
    except Exception as exc:
        print(f"training worker failed: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
