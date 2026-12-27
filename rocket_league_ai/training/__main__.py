"""Run one experiment's training in this process.

This is the manual entry point, not part of the interface: it opens the run from
an experiment's config.json, trains for a number of iterations and prints what
the run actually measured. Nothing is simulated; every number printed comes from
the learner the run is driving.
"""

from __future__ import annotations

import argparse
import sys

from rocket_league_ai.config.io import ConfigError, load_config
from rocket_league_ai.environment.factory import EnvironmentError
from rocket_league_ai.rewards.registry import RewardRegistryError
from rocket_league_ai.training.controller import ControllerError
from rocket_league_ai.training.learner import LearnerError
from rocket_league_ai.training.session import RunError, open_run
from rocket_league_ai.training.trainer import Trainer, TrainerState
from rocket_league_ai.training.writer import RunCheckpointWriter, architecture_of


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m rocket_league_ai.training",
        description="Train one experiment's run until it reaches its iteration target.",
    )
    parser.add_argument("--config", required=True, help="path to the experiment's config.json")
    parser.add_argument(
        "--runs",
        default="runs",
        help="folder the run writes its checkpoints under (default: runs)",
    )
    parser.add_argument("--processes", type=int, default=1, help="environment processes to start (default: 1)")
    parser.add_argument("--iterations", type=int, default=1, help="iterations to train (default: 1)")
    parser.add_argument("--resume", default=None, help="a checkpoint folder to resume from")
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="write a checkpoint every this many iterations (default: 0, never)",
    )
    parser.add_argument("--render", action="store_true", help="let the first environment process render")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.processes < 1:
        print("--processes must be at least 1", file=sys.stderr)
        return 2
    if args.iterations < 1:
        print("--iterations must be at least 1", file=sys.stderr)
        return 2
    if args.save_every < 0:
        print("--save-every cannot be negative", file=sys.stderr)
        return 2

    try:
        experiment = load_config(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    issues = experiment.issues()
    if issues:
        print(f"{args.config} cannot be trained yet:", file=sys.stderr)
        for issue in issues:
            print(f"  - {issue}", file=sys.stderr)
        return 2

    try:
        parts = open_run(
            experiment,
            runs_folder=args.runs,
            processes=args.processes,
            resume_from=args.resume,
            render=args.render,
        )
    except (RunError, ConfigError, ControllerError, LearnerError, EnvironmentError, RewardRegistryError) as exc:
        print(f"the run could not start: {exc}", file=sys.stderr)
        return 1

    print(f"{experiment.name}: {parts.spaces.describe()}", flush=True)
    writer = None
    if args.save_every:
        writer = RunCheckpointWriter(
            parts.controller,
            experiment=experiment.name,
            architecture=architecture_of(experiment, parts.spaces),
            environment_steps=lambda: parts.backend.environment_steps,
        )
    trainer = Trainer(
        parts.backend,
        target_iterations=args.iterations,
        save_checkpoint=writer,
        save_every=args.save_every,
    )
    try:
        trainer.start()
        trainer.run()
    finally:
        trainer.close()

    if trainer.state is not TrainerState.COMPLETED:
        print(f"the run stopped {trainer.state}: {trainer.detail}", file=sys.stderr)
        return 1

    log = trainer.metrics
    print(f"completed {trainer.iteration} iterations")
    if log.names():
        for name in log.names():
            summary = log.summary(name)
            if summary.available and summary.last is not None:
                print(f"  {name}: {summary.last:g} ({summary.count} samples)")
    else:
        print("  no metric was recorded; the learner reported none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
