"""Evaluation: a checkpoint plays, and what it measured is recorded."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from rocket_league_ai.evaluation.results import (
    EvaluationError,
    EvaluationResult,
    EvaluationSettings,
    EvaluationSummary,
    ResultStore,
    evaluate,
    library_versions,
    utc_now,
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


class OpposedEnvironment:
    """A 1v1 game the policy plays for blue only, with a goal on the last step.

    The orange car is driven by nothing; its reward is there so a test can prove the
    learner's return does not include it.
    """

    def __init__(self, *, scoring_team: int | None = 0, length: int = 2) -> None:
        self.scoring_team = scoring_team
        self.length = length
        self.steps = 0
        self.state = self._fresh_state()

    def _fresh_state(self):
        return SimpleNamespace(
            goal_scored=False,
            scoring_team=None,
            cars={
                "blue-0": SimpleNamespace(team_num=0),
                "orange-0": SimpleNamespace(team_num=1),
            },
        )

    def reset(self):
        self.steps = 0
        self.state = self._fresh_state()
        return {"blue-0": [0.0, 0.0]}

    def step(self, actions):
        self.steps += 1
        done = self.steps >= self.length
        if done and self.scoring_team is not None:
            self.state.goal_scored = True
            self.state.scoring_team = self.scoring_team
        return (
            {"blue-0": [0.0, 0.0]},
            {"blue-0": 1.0, "orange-0": 100.0},
            {"blue-0": done},
            {"blue-0": False},
        )

    def close(self) -> None:
        pass


class VersusEnvironment:
    """A 1v1 game that hands both cars to whoever is driving them.

    The state says which team each car is on, which is how an evaluation tells the
    side it measures from the side an opponent drives.
    """

    def __init__(self, *, scoring_team: int | None = 0, length: int = 2) -> None:
        self.scoring_team = scoring_team
        self.length = length
        self.steps = 0
        self.state = self._fresh_state()

    def _fresh_state(self):
        return SimpleNamespace(
            goal_scored=False,
            scoring_team=None,
            cars={
                "blue-0": SimpleNamespace(team_num=0),
                "orange-0": SimpleNamespace(team_num=1),
            },
        )

    def reset(self):
        self.steps = 0
        self.state = self._fresh_state()
        return {"blue-0": [0.0, 0.0], "orange-0": [0.0, 0.0]}

    def step(self, actions):
        self.steps += 1
        done = self.steps >= self.length
        if done and self.scoring_team is not None:
            self.state.goal_scored = True
            self.state.scoring_team = self.scoring_team
        return (
            {"blue-0": [0.0, 0.0], "orange-0": [0.0, 0.0]},
            {"blue-0": 1.0, "orange-0": 100.0},
            {"blue-0": done, "orange-0": done},
            {"blue-0": False, "orange-0": False},
        )

    def close(self) -> None:
        pass


class FixedPolicy:
    def __init__(self, action: int = 0) -> None:
        self.action = action
        self.calls = 0

    def act(self, observation) -> int:
        self.calls += 1
        return self.action


def settings(**overrides) -> EvaluationSettings:
    values = {"episodes": 3, "seed": 7}
    values.update(overrides)
    return EvaluationSettings(**values)


def a_result(**overrides) -> EvaluationResult:
    values = {
        "checkpoint": "ckpt-0001",
        "experiment": "demo",
        "settings": settings(),
        "summary": EvaluationSummary(episodes=2, returns=(1.0, 2.0), lengths=(10, 12)),
        "created_at": utc_now(),
    }
    values.update(overrides)
    return EvaluationResult(**values)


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
    assert summary.goals_against is None
    assert summary.win_rate is None
    assert summary.draw_count is None


def test_goals_are_measured_from_what_the_environment_reports() -> None:
    won = evaluate(OpposedEnvironment(scoring_team=0), FixedPolicy(), settings(episodes=4))
    assert (won.goals_for, won.goals_against) == (4, 0)
    assert won.win_rate == 1.0
    assert won.draw_count == 0

    lost = evaluate(OpposedEnvironment(scoring_team=1), FixedPolicy(), settings(episodes=4))
    assert (lost.goals_for, lost.goals_against) == (0, 4)
    assert lost.win_rate == 0.0

    drawn = evaluate(OpposedEnvironment(scoring_team=None), FixedPolicy(), settings(episodes=4))
    assert (drawn.goals_for, drawn.goals_against) == (0, 0)
    assert drawn.draw_count == 4


def test_a_self_play_episode_has_no_side_to_score_for() -> None:
    """Both teams under the policy: goals are recorded for neither, so they stay absent."""

    class SelfPlayEnvironment(OpposedEnvironment):
        def reset(self):
            observations = super().reset()
            return {**observations, "orange-0": [0.0, 0.0]}

    summary = evaluate(SelfPlayEnvironment(scoring_team=0), FixedPolicy(), settings(episodes=2))

    assert summary.goals_for is None
    assert summary.win_rate is None


def test_a_reward_from_an_opponent_is_not_the_learners_return() -> None:
    summary = evaluate(OpposedEnvironment(), FixedPolicy(), settings(episodes=2))

    assert summary.returns == (2.0, 2.0), "1.0 per step for blue, never the orange 100.0"


def test_the_seed_is_applied_and_the_callers_random_state_comes_back() -> None:
    class RandomEnvironment(CountingEnvironment):
        def __init__(self) -> None:
            super().__init__(length=1)
            self.draws: list[float] = []

        def reset(self):
            self.draws.append(random.random())
            return super().reset()

    first = RandomEnvironment()
    evaluate(first, FixedPolicy(), settings(episodes=3, seed=99))
    second = RandomEnvironment()
    evaluate(second, FixedPolicy(), settings(episodes=3, seed=99))
    other = RandomEnvironment()
    evaluate(other, FixedPolicy(), settings(episodes=3, seed=100))

    assert first.draws == second.draws, "the same seed replays the same run"
    assert first.draws != other.draws

    random.seed(4242)
    before = random.getstate()
    evaluate(RandomEnvironment(), FixedPolicy(), settings(episodes=1, seed=7))
    assert random.getstate() == before, "seeding an evaluation does not disturb the caller"


def test_an_evaluation_that_would_play_nothing_is_refused() -> None:
    with pytest.raises(EvaluationError, match="at least one episode"):
        evaluate(CountingEnvironment(), FixedPolicy(), settings(episodes=0))


def test_a_result_is_recorded_and_read_back_with_its_settings(tmp_path) -> None:
    store = ResultStore(tmp_path / "evaluations")
    result = a_result(created_at="2026-12-27T18:00:00+00:00")

    path = store.save(result)

    assert path.is_file()
    assert json.loads(path.read_text())["metrics"]["average_return"] == 1.5
    read_back = store.results()
    assert len(read_back) == 1
    assert read_back[0].checkpoint == "ckpt-0001"
    assert read_back[0].settings == settings()
    assert store.for_checkpoint("ckpt-0001")[0].summary.episodes == 2
    assert store.for_checkpoint("other") == ()


def test_two_results_saved_in_the_same_moment_both_survive(tmp_path) -> None:
    store = ResultStore(tmp_path / "evaluations")
    moment = utc_now()

    for _ in range(3):
        store.save(a_result(created_at=moment))

    assert len(store.paths()) == 3
    assert len(store.results()) == 3


def test_a_result_is_stamped_in_utc() -> None:
    stamp = utc_now()
    moment = datetime.fromisoformat(stamp)

    assert moment.utcoffset() == timedelta(0)
    assert stamp.endswith("+00:00")


def test_the_library_versions_are_recorded() -> None:
    versions = library_versions()

    assert "rlgym" in versions, "the evaluation runs on rlgym, so its version is recorded"
    assert all(value for value in versions.values())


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
    assert result.environment["team_size"] == config.environment.team_size
    assert result.environment["spawn_opponents"] is False
    assert result.library_versions
    stored = results_store(tmp_path).for_checkpoint("ckpt-0001")
    assert len(stored) == 1
    assert stored[0].settings.episodes == 2
    assert stored[0].environment == result.environment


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


def test_evaluating_against_spawned_opponents_is_refused(tmp_path) -> None:
    from rocket_league_ai.config.models import EnvironmentConfig, ExperimentConfig
    from rocket_league_ai.evaluation.evaluator import run_evaluation

    config = ExperimentConfig(
        name="demo", environment=EnvironmentConfig(spawn_opponents=True, team_size=1)
    )

    with pytest.raises(EvaluationError, match="opponent cars"):
        run_evaluation(
            config,
            "ckpt-0001",
            experiment_root=tmp_path,
            environment=CountingEnvironment(),
            policy=FixedPolicy(),
        )


def test_a_configured_opponent_is_the_checkpoint_to_play_against() -> None:
    from rocket_league_ai.config.models import EvaluationConfig

    assert EvaluationConfig().issues() == []
    assert EvaluationConfig().opponent_checkpoint is None
    assert EvaluationConfig(opponent="none").opponent_checkpoint is None
    assert EvaluationConfig(opponent="  ").opponent_checkpoint is None
    assert EvaluationConfig(opponent="ckpt-0002").opponent_checkpoint == "ckpt-0002"
    assert EvaluationConfig(opponent="ckpt-0002").issues() == []


def test_an_opponent_drives_the_other_side_and_is_not_measured() -> None:
    learner = FixedPolicy(action=0)
    opponent = FixedPolicy(action=1)

    summary = evaluate(
        VersusEnvironment(scoring_team=1),
        learner,
        settings(episodes=2),
        opponent_policy=opponent,
    )

    assert summary.returns == (2.0, 2.0), "the learner's reward only, never the orange 100.0"
    assert (summary.goals_for, summary.goals_against) == (0, 2)
    assert summary.win_rate == 0.0
    assert learner.calls > 0 and opponent.calls > 0, "both sides were driven"


def test_an_opponent_needs_an_environment_that_says_which_team_is_which() -> None:
    class Anonymous(CountingEnvironment):
        def reset(self):
            return {"blue-0": [0.0, 0.0], "orange-0": [0.0, 0.0]}

    with pytest.raises(EvaluationError, match="two teams"):
        evaluate(Anonymous(), FixedPolicy(), settings(episodes=1), opponent_policy=FixedPolicy())


def test_the_opponent_is_recorded_with_the_settings_and_the_environment() -> None:
    from rocket_league_ai.config.models import EnvironmentConfig
    from rocket_league_ai.evaluation.evaluator import environment_provenance

    settings_with_opponent = EvaluationSettings(episodes=2, opponent="ckpt-0002")

    assert EvaluationSettings.from_dict(settings_with_opponent.to_dict()) == settings_with_opponent
    assert settings_with_opponent.to_dict()["opponent"] == "ckpt-0002"
    assert EvaluationSettings(episodes=1, opponent=" ").issues()
    provenance = environment_provenance(EnvironmentConfig(), opponent="ckpt-0002")
    assert provenance["opponent"] == "ckpt-0002"
    assert provenance["spawn_opponents"] is False


def test_a_result_can_be_marked_as_the_best_one(tmp_path) -> None:
    """The mark is a person's choice, so it is recorded next to the results, not scored."""
    store = ResultStore(tmp_path / "evaluations")
    first = store.save(a_result(checkpoint="ckpt-0001", created_at="2026-12-27T10:00:00+00:00"))
    second = store.save(a_result(checkpoint="ckpt-0002", created_at="2026-12-27T11:00:00+00:00"))

    assert store.best() is None
    store.mark_best(first)
    assert store.best() == first
    assert len(store.results()) == 2, "the marker is not a result of its own"
    assert [result.checkpoint for _, result in store.entries()] == ["ckpt-0002", "ckpt-0001"]

    store.mark_best(second)
    assert store.best() == second
    store.clear_best()
    assert store.best() is None
    assert len(store.paths()) == 2, "clearing the mark keeps the results"


def test_marking_something_that_is_not_a_result_is_refused(tmp_path) -> None:
    store = ResultStore(tmp_path / "evaluations")

    with pytest.raises(EvaluationError, match="not a recorded evaluation result"):
        store.mark_best(tmp_path / "nope.json")


def test_a_best_marker_for_a_deleted_result_reads_as_no_mark(tmp_path) -> None:
    store = ResultStore(tmp_path / "evaluations")
    path = store.save(a_result())
    store.mark_best(path)
    path.unlink()

    assert store.best() is None
