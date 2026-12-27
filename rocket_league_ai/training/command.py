"""The command that starts a real training run.

The supervisor starts a worker as a process with a command line, so the way to
run a real experiment under it is the same entry point a person uses by hand.
This module builds that command from the values the app already holds, so the
supervisor and the command line cannot drift apart.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

#: The module a run is started with.
RUN_MODULE = "rocket_league_ai.training"
#: The module that runs a training run under the supervisor.
WORKER_MODULE = "rocket_league_ai.training.worker"


def run_command(
    config_path: str,
    *,
    runs_folder: str,
    processes: int,
    iterations: int,
    resume: str | None = None,
    save_every: int | None = None,
    render: bool = False,
    python: str | None = None,
) -> list[str]:
    """The command line for one real run."""
    if processes < 1:
        raise ValueError("processes must be at least 1")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    command = [
        python or sys.executable,
        "-m",
        RUN_MODULE,
        "--config",
        config_path,
        "--runs",
        runs_folder,
        "--processes",
        str(processes),
        "--iterations",
        str(iterations),
    ]
    if resume:
        command.extend(["--resume", resume])
    if save_every is not None:
        command.extend(["--save-every", str(save_every)])
    if render:
        command.append("--render")
    return command


def describe(command: Sequence[str]) -> str:
    """The command as a person would type it, quoted so a path with spaces is clear."""
    import shlex

    return shlex.join(command)


def worker_command(
    config_path: str,
    *,
    runs_folder: str,
    processes: int,
    iterations: int,
    save_every: int | None = None,
    python: str | None = None,
) -> list[str]:
    """The command line for a real run that speaks the supervisor's protocol."""
    if processes < 1:
        raise ValueError("processes must be at least 1")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    command = [
        python or sys.executable,
        "-m",
        WORKER_MODULE,
        "--real",
        "--config",
        config_path,
        "--runs",
        runs_folder,
        "--processes",
        str(processes),
        "--target-iterations",
        str(iterations),
    ]
    if save_every is not None:
        command.extend(["--save-every", str(save_every)])
    return command
