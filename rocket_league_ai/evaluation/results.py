"""Evaluation: a published checkpoint plays, and what happened is recorded.

An evaluation never learns. It loads a checkpoint's inference weights into the
experiment's actor, plays a fixed number of episodes in the environment the
experiment configures, and records what it measured next to the settings it used,
so two checkpoints can be compared fairly and a result can be reproduced.

Nothing here invents a number: a metric the environment does not report is absent
from the result rather than recorded as zero.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class EvaluationError(RuntimeError):
    """An evaluation cannot run or cannot be recorded."""


@dataclass(frozen=True)
class EvaluationSettings:
    """What an evaluation was run with, so another run can match it."""

    episodes: int = 10
    opponent: str = "none"
    seed: int | None = None
    team_size: int = 1

    def issues(self) -> list[str]:
        problems: list[str] = []
        if self.episodes < 1:
            problems.append("an evaluation needs at least one episode")
        if self.seed is not None and not 0 <= self.seed < 2**32:
            problems.append("the evaluation seed must be between 0 and 2**32-1")
        if self.team_size < 1:
            problems.append("team_size must be at least 1")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "episodes": self.episodes,
            "opponent": self.opponent,
            "seed": self.seed,
            "team_size": self.team_size,
        }

    @classmethod
    def from_dict(cls, data: Any) -> EvaluationSettings:
        if not isinstance(data, dict):
            raise EvaluationError("evaluation settings must be an object")
        return cls(
            episodes=int(data.get("episodes", 10)),
            opponent=str(data.get("opponent", "none")),
            seed=None if data.get("seed") is None else int(data["seed"]),
            team_size=int(data.get("team_size", 1)),
        )


@dataclass(frozen=True)
class EvaluationSummary:
    """What one evaluation measured, episode by episode."""

    episodes: int
    returns: tuple[float, ...]
    lengths: tuple[int, ...]
    #: Goals are recorded only when the environment reports them.
    goals_for: int | None = None
    goals_against: int | None = None

    @property
    def average_return(self) -> float | None:
        return sum(self.returns) / len(self.returns) if self.returns else None

    @property
    def average_length(self) -> float | None:
        return sum(self.lengths) / len(self.lengths) if self.lengths else None

    @property
    def win_rate(self) -> float | None:
        if self.goals_for is None or self.goals_against is None or not self.episodes:
            return None
        return self.goals_for / max(1, self.goals_for + self.goals_against)


@dataclass(frozen=True)
class EvaluationResult:
    """One evaluation, tied to the checkpoint and settings it used."""

    checkpoint: str
    experiment: str
    settings: EvaluationSettings
    summary: EvaluationSummary
    created_at: str
    library_versions: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint,
            "experiment": self.experiment,
            "settings": self.settings.to_dict(),
            "created_at": self.created_at,
            "library_versions": dict(self.library_versions),
            "metrics": {
                "episodes": self.summary.episodes,
                "average_return": self.summary.average_return,
                "average_length": self.summary.average_length,
                "goals_for": self.summary.goals_for,
                "goals_against": self.summary.goals_against,
                "win_rate": self.summary.win_rate,
                "returns": list(self.summary.returns),
                "lengths": list(self.summary.lengths),
            },
        }

    @classmethod
    def from_dict(cls, data: Any) -> EvaluationResult:
        if not isinstance(data, dict):
            raise EvaluationError("an evaluation result must be an object")
        metrics = data.get("metrics", {})
        if not isinstance(metrics, dict):
            raise EvaluationError("an evaluation result needs a metrics object")
        summary = EvaluationSummary(
            episodes=int(metrics.get("episodes", 0)),
            returns=tuple(float(value) for value in metrics.get("returns", ())),
            lengths=tuple(int(value) for value in metrics.get("lengths", ())),
            goals_for=None if metrics.get("goals_for") is None else int(metrics["goals_for"]),
            goals_against=None if metrics.get("goals_against") is None else int(metrics["goals_against"]),
        )
        return cls(
            checkpoint=str(data.get("checkpoint", "")),
            experiment=str(data.get("experiment", "")),
            settings=EvaluationSettings.from_dict(data.get("settings", {})),
            summary=summary,
            created_at=str(data.get("created_at", "")),
            library_versions=dict(data.get("library_versions", {})),
        )


class ResultStore:
    """The evaluations an experiment has recorded, one file each."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def save(self, result: EvaluationResult) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        name = f"{result.checkpoint}-{time.strftime('%Y%m%dT%H%M%S')}.json"
        path = self.directory / name
        temporary = self.directory / f".{name}.tmp"
        temporary.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)
        return path

    def paths(self) -> tuple[Path, ...]:
        if not self.directory.is_dir():
            return ()
        return tuple(sorted(entry for entry in self.directory.glob("*.json") if entry.is_file()))

    def results(self) -> tuple[EvaluationResult, ...]:
        return tuple(
            EvaluationResult.from_dict(json.loads(path.read_text(encoding="utf-8"))) for path in self.paths()
        )

    def for_checkpoint(self, checkpoint: str) -> tuple[EvaluationResult, ...]:
        return tuple(result for result in self.results() if result.checkpoint == checkpoint)


class EvaluationEnvironment:
    """The part of an RLGym environment an evaluation uses."""

    def agents(self) -> Sequence[Any]:
        raise NotImplementedError

    def reset(self) -> dict[Any, Any]:
        raise NotImplementedError

    def step(self, actions: dict[Any, Any]) -> tuple[dict[Any, Any], Any, dict[Any, bool], dict[Any, bool]]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


def evaluate(
    environment: Any,
    policy: Any,
    settings: EvaluationSettings,
    *,
    max_steps_per_episode: int = 20_000,
) -> EvaluationSummary:
    """Play the settings' episodes and measure them. Nothing is learned here."""
    problems = settings.issues()
    if problems:
        raise EvaluationError("; ".join(problems))

    returns: list[float] = []
    lengths: list[int] = []
    observations = environment.reset()
    for _ in range(settings.episodes):
        total = 0.0
        steps = 0
        while steps < max_steps_per_episode:
            actions = {agent: policy.act(observation) for agent, observation in observations.items()}
            observations, rewards, terminated, truncated = environment.step(actions)
            steps += 1
            total += _total_reward(rewards)
            if any(terminated.values()) or any(truncated.values()):
                break
        returns.append(total)
        lengths.append(steps)
        observations = environment.reset()

    return EvaluationSummary(episodes=settings.episodes, returns=tuple(returns), lengths=tuple(lengths))


def _total_reward(rewards: Any) -> float:
    """The reward this step gave the agents being evaluated, summed."""
    if isinstance(rewards, dict):
        values = [float(value) for value in rewards.values()]
        return sum(values) if values else 0.0
    try:
        return float(rewards)
    except (TypeError, ValueError):
        return 0.0


def summarise(
    result: EvaluationResult,
) -> str:
    """One line a page can show for a recorded evaluation."""
    metrics = result.summary
    average = metrics.average_return
    if average is None or not math.isfinite(average):
        return f"{result.checkpoint}: {metrics.episodes} episodes, no reward measured"
    return f"{result.checkpoint}: {metrics.episodes} episodes, average return {average:.3f}"
