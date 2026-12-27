"""Opening a run: the spaces the processes report, and what the run measures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from rocket_league_ai.config.models import ExperimentConfig, NetworkConfig  # noqa: E402
from rocket_league_ai.training.controller import checkpoint_folder  # noqa: E402
from rocket_league_ai.training.session import (  # noqa: E402
    RunError,
    open_run,
    read_metrics,
    spaces_from,
)

SPACES = {0: {"blue-0": (("real", 92), ("discrete", 90))}}


class FakeEnvironments:
    """Stands in for the environment processes, so nothing is spawned."""

    def __init__(self, spaces_data: dict[int, dict[Any, tuple[Any, Any]]]) -> None:
        self.spaces_data = spaces_data
        self.started: tuple[int, bool] | None = None
        self.closed = False

    @property
    def n_procs(self) -> int:
        return 1

    def init_processes(self, n_processes: int, spawn_delay: Any = None, render: bool = False, render_delay: Any = None):
        self.started = (n_processes, render)
        return self.spaces_data

    def collect_env_responses(self, prev_obs_data: Any, prev_state_info: Any):
        return (0, {}, {}, {}, {}, self.spaces_data)

    def send_env_actions(self, env_actions: Any) -> None:
        pass

    def add_processes(self, count: int, spawn_delay: Any = None) -> None:
        pass

    def cleanup(self) -> None:
        self.closed = True


def write_networks(directory: Path) -> Path:
    (directory / "networks.py").write_text(
        "from torch import nn\n"
        "def build_actor(obs_dim, action_dim):\n"
        "    return nn.Sequential(nn.Linear(obs_dim, 32), nn.ReLU(), nn.Linear(32, action_dim))\n"
        "def build_critic(obs_dim):\n"
        "    return nn.Sequential(nn.Linear(obs_dim, 32), nn.ReLU(), nn.Linear(32, 1))\n"
    )
    return directory


def config_for(directory: Path) -> ExperimentConfig:
    return ExperimentConfig(name="run", networks=NetworkConfig(search_paths=(str(directory),)))


def test_the_reported_spaces_become_what_the_app_describes():
    spaces = spaces_from(SPACES)

    assert (spaces.obs_dim, spaces.action_dim, spaces.action_space_type) == (92, 90, "discrete")


def test_processes_that_report_no_agents_are_an_error():
    with pytest.raises(RunError, match="no agents"):
        spaces_from({0: {}})


def test_a_metric_that_is_not_one_number_is_left_out():
    class Controller:
        class metrics_logger:
            @staticmethod
            def get_metrics() -> dict[str, Any]:
                return {
                    "loss": 0.5,
                    "nested": {"entropy": 2},
                    "histogram": [1, 2, 3],
                    "flag": True,
                }

    assert read_metrics(Controller()) == {"loss": 0.5, "nested/entropy": 2.0}


def test_a_controller_without_a_logger_measures_nothing():
    assert read_metrics(object()) == {}


def test_opening_a_run_loads_the_controller_on_the_spaces_the_processes_reported(tmp_path):
    envs = FakeEnvironments(SPACES)

    parts = open_run(
        config_for(write_networks(tmp_path)),
        runs_folder=str(tmp_path / "runs"),
        processes=1,
        envs=envs,
    )

    assert envs.started == (1, False)
    assert parts.controller.obs_space == ("real", 92)
    assert parts.controller.action_space == ("discrete", 90)
    assert parts.spaces.describe() == "obs 92, action 90 (discrete)"
    assert Path(checkpoint_folder(parts.controller)).parent == tmp_path / "runs"


def test_closing_a_run_closes_the_environment_processes(tmp_path):
    envs = FakeEnvironments(SPACES)
    parts = open_run(config_for(write_networks(tmp_path)), runs_folder=str(tmp_path / "runs"), processes=1, envs=envs)

    parts.close()

    assert envs.closed


def test_the_command_line_reports_an_experiment_that_cannot_train(tmp_path, capsys):
    from rocket_league_ai.training.__main__ import main

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"name": ""}))

    assert main(["--config", str(config)]) == 2
    assert "cannot be trained yet" in capsys.readouterr().err


def test_the_environment_processes_printing_goes_to_stderr(tmp_path, capsys):
    class ChattyEnvironments(FakeEnvironments):
        def init_processes(self, *args, **kwargs):
            print("Spawning processes...")
            print("Initializing processes...")
            return super().init_processes(*args, **kwargs)

        def cleanup(self) -> None:
            print("Cleaning up processes...")
            super().cleanup()

    envs = ChattyEnvironments(SPACES)
    parts = open_run(config_for(write_networks(tmp_path)), runs_folder=str(tmp_path / "runs"), processes=1, envs=envs)
    parts.close()

    captured = capsys.readouterr()
    assert captured.out == "", "a worker's stdout carries protocol lines and nothing else"
    assert "Spawning processes" in captured.err
    assert "Cleaning up processes" in captured.err
