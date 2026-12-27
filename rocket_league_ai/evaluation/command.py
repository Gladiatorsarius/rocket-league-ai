"""The command that runs one evaluation in its own process.

The supervisor starts a process with a command line, so the way to evaluate a
checkpoint under it is the same entry point a person uses by hand. This module
builds that command from the values the app already holds, so the two cannot
drift apart.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

#: The module one evaluation is run with.
WORKER_MODULE = "rocket_league_ai.evaluation.worker"


def evaluation_command(
    config_path: str,
    checkpoint: str,
    *,
    experiment_root: str | None = None,
    episodes: int | None = None,
    seed: int | None = None,
    opponent: str | None = None,
    python: str | None = None,
) -> list[str]:
    """The command line for one evaluation."""
    if episodes is not None and episodes < 1:
        raise ValueError("episodes must be at least 1")
    command = [
        python or sys.executable,
        "-m",
        WORKER_MODULE,
        "--config",
        config_path,
        "--checkpoint",
        checkpoint,
    ]
    if experiment_root:
        command.extend(["--experiment-root", experiment_root])
    if episodes is not None:
        command.extend(["--episodes", str(episodes)])
    if seed is not None:
        command.extend(["--seed", str(seed)])
    if opponent:
        command.extend(["--opponent", opponent])
    return command


def describe(command: Sequence[str]) -> str:
    """The command as a person would type it, quoted so a path with spaces is clear."""
    import shlex

    return " ".join(shlex.quote(part) for part in command)
