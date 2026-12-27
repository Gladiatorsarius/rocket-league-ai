"""The evaluation process: progress on stdout, a cancel that records nothing."""

from __future__ import annotations

import io
import json

from rocket_league_ai.evaluation.command import describe, evaluation_command
from rocket_league_ai.evaluation.results import EvaluationSettings, ResultStore
from rocket_league_ai.evaluation.worker import EvaluationWorker, run_worker


class CountingEnvironment:
    def __init__(self, *, length: int = 2, reward: float = 0.5) -> None:
        self.length = length
        self.reward = reward
        self.steps = 0

    def reset(self):
        self.steps = 0
        return {"blue-0": [0.0, 0.0]}

    def step(self, actions):
        self.steps += 1
        done = self.steps >= self.length
        return (
            {"blue-0": [0.0, 0.0]},
            {"blue-0": self.reward},
            {"blue-0": done},
            {"blue-0": False},
        )

    def close(self) -> None:
        pass


class FixedPolicy:
    def act(self, observation) -> int:
        return 0


class CancellingPolicy(FixedPolicy):
    """Cancels the run on its first action, so the cancel lands between episodes."""

    def __init__(self, holder: dict) -> None:
        self.holder = holder

    def act(self, observation) -> int:
        worker = self.holder.get("worker")
        if worker is not None:
            worker.cancel()
        return 0


def published_experiment(tmp_path):
    """A real checkpoint on disk, so the run resolves it the way the app does."""
    import torch
    from rocket_league_ai.config.models import ExperimentConfig
    from rocket_league_ai.training.checkpoints import (
        Architecture,
        CheckpointManager,
        new_metadata,
    )

    architecture = Architecture(
        actor="standins:build_actor",
        critic="standins:build_critic",
        obs_dim=2,
        action_dim=2,
        action_space="discrete",
    )
    CheckpointManager(tmp_path / "checkpoints").publish(
        new_metadata("ckpt-0001", "demo", 5, 512, architecture, config_digest="0" * 64),
        state={"actor.weight": torch.zeros(1)},
        snapshot={"actor.weight": torch.zeros(1)},
    )
    return ExperimentConfig(name="demo")


def events(output: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]


def a_worker(tmp_path, output, *, episodes=2, policy=None):
    return EvaluationWorker(
        config=published_experiment(tmp_path),
        checkpoint="ckpt-0001",
        experiment_root=tmp_path,
        settings=EvaluationSettings(episodes=episodes, seed=3),
        output=output,
        environment=CountingEnvironment(),
        policy=policy or FixedPolicy(),
    )


def test_the_process_reports_every_episode_and_then_the_result(tmp_path) -> None:
    output = io.StringIO()

    code = a_worker(tmp_path, output, episodes=3).run()

    assert code == 0
    said = events(output)
    assert [event["type"] for event in said] == [
        "evaluation_started",
        "evaluation_progress",
        "evaluation_progress",
        "evaluation_progress",
        "evaluation_finished",
    ]
    assert [event["episodes_done"] for event in said if event["type"] == "evaluation_progress"] == [
        1,
        2,
        3,
    ]
    finished = said[-1]
    assert finished["checkpoint"] == "ckpt-0001"
    assert finished["result"]["metrics"]["episodes"] == 3
    assert finished["result"]["metrics"]["average_return"] == 1.0
    stored = ResultStore(tmp_path / "evaluations").for_checkpoint("ckpt-0001")
    assert len(stored) == 1


def test_a_cancelled_run_says_so_and_records_nothing(tmp_path) -> None:
    output = io.StringIO()
    holder: dict = {}
    worker = a_worker(tmp_path, output, episodes=5, policy=CancellingPolicy(holder))
    holder["worker"] = worker

    code = run_worker(worker, io.StringIO('{"command": "cancel"}\n'))

    assert code == 0
    said = events(output)
    assert said[-1]["type"] == "evaluation_cancelled"
    assert "cancelled after 1 of 5 episodes" in said[-1]["message"]
    assert ResultStore(tmp_path / "evaluations").paths() == ()


def test_a_run_that_cannot_start_says_why(tmp_path) -> None:
    output = io.StringIO()
    worker = EvaluationWorker(
        config=published_experiment(tmp_path),
        checkpoint="missing",
        experiment_root=tmp_path,
        settings=EvaluationSettings(episodes=1),
        output=output,
        environment=CountingEnvironment(),
        policy=FixedPolicy(),
    )

    code = worker.run()

    assert code == 1
    said = events(output)
    assert said[-1]["type"] == "evaluation_error"
    assert said[-1]["message"]


def test_the_command_line_runs_the_evaluation_module(tmp_path) -> None:
    command = evaluation_command(
        str(tmp_path / "config.json"),
        "ckpt-0001",
        experiment_root=str(tmp_path),
        episodes=4,
        seed=11,
        python="/usr/bin/python3",
    )

    assert command[1:3] == ["-m", "rocket_league_ai.evaluation.worker"]
    assert command[command.index("--checkpoint") + 1] == "ckpt-0001"
    assert command[command.index("--episodes") + 1] == "4"
    assert command[command.index("--seed") + 1] == "11"
    assert "--opponent" not in command, "a solo run does not name an opponent"


def test_the_command_line_names_the_opponent(tmp_path) -> None:
    command = evaluation_command(
        str(tmp_path / "config.json"), "ckpt-0001", opponent="ckpt-0002", python="/usr/bin/python3"
    )

    assert command[command.index("--opponent") + 1] == "ckpt-0002"
    assert "evaluation.worker" in describe(command)
