"""Evaluation: a checkpoint plays, and what it measured is recorded."""

from __future__ import annotations

import json

import pytest
from rocket_league_ai.evaluation.results import (
    EvaluationError,
    EvaluationResult,
    EvaluationSettings,
    EvaluationSummary,
    ResultStore,
    evaluate,
    summarise,
)


class CountingEnvironment:
    """An environment whose episodes end after a fixed number of steps."""

    def __init__(self, *, length: int = 3, reward: float = 0.5) -> None:
        self.length = length
        self.reward = reward
        self.steps = 0
        self.resets = 0
        self.closed = False

    def reset(self) -> dict[str, list[float]]:
        self.steps = 0
        self.resets += 1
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
        self.closed = True


class FixedPolicy:
    def __init__(self, action: int = 0) -> None:
        self.action = action
        self.calls = 0

    def act(self, observation) -> int:
        self.calls += 1
        return self.action


def settings(**overrides) -> EvaluationSettings:
    values = {"episodes": 3, "opponent": "none", "seed": 7, "team_size": 1}
    values.update(overrides)
    return EvaluationSettings(**values)


def test_an_evaluation_plays_the_episodes_it_was_asked_for() -> None:
    environment = CountingEnvironment(length=4, reward=0.5)

    summary = evaluate(environment, FixedPolicy(), settings(episodes=3))

    assert summary.episodes == 3
    assert summary.lengths == (4, 4, 4)
    assert summary.returns == (2.0, 2.0, 2.0)
    assert summary.average_return == 2.0
    assert summary.average_length == 4.0
    assert environment.resets == 4, "the last reset prepares the next episode"


def test_goals_stay_absent_when_the_environment_does_not_report_them() -> None:
    summary = evaluate(CountingEnvironment(), FixedPolicy(), settings(episodes=1))

    assert summary.goals_for is None
    assert summary.win_rate is None


def test_an_evaluation_that_would_play_nothing_is_refused() -> None:
    with pytest.raises(EvaluationError, match="at least one episode"):
        evaluate(CountingEnvironment(), FixedPolicy(), settings(episodes=0))


def test_a_result_is_recorded_and_read_back_with_its_settings(tmp_path) -> None:
    store = ResultStore(tmp_path / "evaluations")
    result = EvaluationResult(
        checkpoint="ckpt-0001",
        experiment="demo",
        settings=settings(),
        summary=EvaluationSummary(episodes=2, returns=(1.0, 2.0), lengths=(10, 12)),
        created_at="2026-12-27T18:00:00",
    )

    path = store.save(result)

    assert path.is_file()
    assert json.loads(path.read_text())["metrics"]["average_return"] == 1.5
    read_back = store.results()
    assert len(read_back) == 1
    assert read_back[0].checkpoint == "ckpt-0001"
    assert read_back[0].settings == settings()
    assert store.for_checkpoint("ckpt-0001")[0].summary.episodes == 2
    assert store.for_checkpoint("other") == ()


def test_a_result_reads_as_one_line() -> None:
    result = EvaluationResult(
        checkpoint="ckpt-0001",
        experiment="demo",
        settings=settings(),
        summary=EvaluationSummary(episodes=2, returns=(1.0, 2.0), lengths=(10, 12)),
        created_at="",
    )

    assert "ckpt-0001" in summarise(result)
    assert "1.500" in summarise(result)


def test_evaluating_a_published_checkpoint_records_the_result(tmp_path) -> None:
    """The checkpoint is resolved from the experiment's own folder, not passed in."""
    import torch
    from rocket_league_ai.config.models import ExperimentConfig
    from rocket_league_ai.evaluation.evaluator import results_store, run_evaluation
    from rocket_league_ai.training.checkpoints import Architecture, CheckpointManager, new_metadata

    architecture = Architecture(
        actor="standins:build_actor",
        critic="standins:build_critic",
        obs_dim=2,
        action_dim=2,
        action_space="discrete",
    )
    manager = CheckpointManager(tmp_path / "checkpoints")
    manager.publish(
        new_metadata("ckpt-0001", "demo", 5, 512, architecture, config_digest="0" * 64),
        state={"actor.weight": torch.zeros(1)},
        snapshot={"actor.weight": torch.zeros(1)},
    )
    config = ExperimentConfig(name="demo")

    result = run_evaluation(
        config,
        "ckpt-0001",
        experiment_root=tmp_path,
        settings=settings(episodes=2),
        environment=CountingEnvironment(length=2, reward=1.0),
        policy=FixedPolicy(),
    )

    assert result.checkpoint == "ckpt-0001"
    assert result.experiment == "demo"
    assert result.summary.episodes == 2
    assert result.summary.average_return == 2.0
    stored = results_store(tmp_path).for_checkpoint("ckpt-0001")
    assert len(stored) == 1
    assert stored[0].settings.episodes == 2


def test_a_checkpoint_that_does_not_exist_is_refused(tmp_path) -> None:
    from rocket_league_ai.config.models import ExperimentConfig
    from rocket_league_ai.evaluation.evaluator import run_evaluation
    from rocket_league_ai.observer.snapshot import CheckpointError

    with pytest.raises(CheckpointError):
        run_evaluation(
            ExperimentConfig(name="demo"),
            "missing",
            experiment_root=tmp_path,
            settings=settings(episodes=1),
            environment=CountingEnvironment(),
            policy=FixedPolicy(),
        )
