"""The command a real run is started with."""

from __future__ import annotations

import pytest
from rocket_league_ai.training.command import describe, run_command


def test_the_command_names_the_entry_point_and_the_experiment() -> None:
    command = run_command("/experiments/demo/config.json", runs_folder="/runs", processes=2, iterations=5)

    assert command[1:3] == ["-m", "rocket_league_ai.training"]
    assert "--config" in command
    assert command[command.index("--config") + 1] == "/experiments/demo/config.json"
    assert command[command.index("--processes") + 1] == "2"
    assert command[command.index("--iterations") + 1] == "5"


def test_a_resume_and_a_save_cadence_reach_the_command() -> None:
    command = run_command(
        "config.json", runs_folder="runs", processes=1, iterations=1, resume="/runs/run/1", save_every=3, render=True
    )

    assert command[command.index("--resume") + 1] == "/runs/run/1"
    assert command[command.index("--save-every") + 1] == "3"
    assert command[-1] == "--render"


def test_a_run_that_would_do_nothing_is_refused() -> None:
    with pytest.raises(ValueError, match="processes"):
        run_command("config.json", runs_folder="runs", processes=0, iterations=1)
    with pytest.raises(ValueError, match="iterations"):
        run_command("config.json", runs_folder="runs", processes=1, iterations=0)


def test_the_command_reads_as_one_line() -> None:
    command = run_command("c.json", runs_folder="runs", processes=1, iterations=1, python="/usr/bin/python3")

    assert describe(command).startswith("/usr/bin/python3 -m rocket_league_ai.training")


def test_the_worker_command_runs_the_real_run_under_the_supervisor() -> None:
    from rocket_league_ai.training.command import worker_command

    command = worker_command("config.json", runs_folder="runs", processes=2, iterations=40, save_every=5)

    assert command[1:4] == ["-m", "rocket_league_ai.training.worker", "--real"]
    assert command[command.index("--config") + 1] == "config.json"
    assert command[command.index("--target-iterations") + 1] == "40"
    assert command[command.index("--save-every") + 1] == "5"
    assert "--resume" not in command
