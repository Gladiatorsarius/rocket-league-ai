"""Evaluation: a published checkpoint plays, and what happened is recorded.

An evaluation never learns. It loads a checkpoint's inference weights into the
experiment's actor, plays a fixed number of episodes in the environment the
experiment configures, and records what it measured next to the settings it used,
so two checkpoints can be compared fairly and a result can be reproduced.

Nothing here invents a number: a metric the environment does not report is absent
from the result rather than recorded as zero. The seed the settings name is applied
to the run, and the environment the result describes is the one that was built.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

#: The libraries a result depends on; only the ones actually installed are recorded.
EVALUATION_LIBRARIES = (
    "rlgym",
    "rlgym-rocket-league",
    "rlgym-api",
    "rlgym-learn",
    "rlgym-learn-algos",
    "rocketsim",
    "torch",
)


class EvaluationError(RuntimeError):
    """An evaluation cannot run or cannot be recorded."""


class EvaluationCancelled(EvaluationError):
    """Someone stopped the evaluation before it finished its episodes."""


def utc_now() -> str:
    """The moment a result was recorded, in UTC and with its offset."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


def library_versions() -> dict[str, str]:
    """The versions of the libraries the run used, as installed right now."""
    found: dict[str, str] = {}
    for name in EVALUATION_LIBRARIES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found


@dataclass(frozen=True)
class EvaluationSettings:
    """What an evaluation was run with, so another run can match it."""

    episodes: int = 10
    seed: int | None = None
    #: The published checkpoint the evaluated one plays against, or None for a solo run.
    opponent: str | None = None

    def issues(self) -> list[str]:
        problems: list[str] = []
        if self.episodes < 1:
            problems.append("an evaluation needs at least one episode")
        if self.seed is not None and not 0 <= self.seed < 2**32:
            problems.append("the evaluation seed must be between 0 and 2**32-1")
        if self.opponent is not None and not self.opponent.strip():
            problems.append("the opponent checkpoint must not be empty")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {"episodes": self.episodes, "seed": self.seed, "opponent": self.opponent}

    @classmethod
    def from_dict(cls, data: Any) -> EvaluationSettings:
        if not isinstance(data, dict):
            raise EvaluationError("evaluation settings must be an object")
        opponent = data.get("opponent")
        return cls(
            episodes=int(data.get("episodes", 10)),
            seed=None if data.get("seed") is None else int(data["seed"]),
            opponent=None if opponent is None else str(opponent),
        )


@dataclass(frozen=True)
class EvaluationSummary:
    """What one evaluation measured, episode by episode."""

    episodes: int
    returns: tuple[float, ...]
    lengths: tuple[int, ...]
    #: Goals are recorded only when the environment reports scoring and only for a
    #: side that is being evaluated; a goal ends an episode, so a goal count is also
    #: a count of episodes.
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
        """The share of episodes the evaluated side won. Absent when unmeasured."""
        if self.goals_for is None or not self.episodes:
            return None
        return self.goals_for / self.episodes

    @property
    def draw_count(self) -> int | None:
        """Episodes that ended without a goal. Absent when goals are unmeasured."""
        if self.goals_for is None or self.goals_against is None:
            return None
        return max(0, self.episodes - self.goals_for - self.goals_against)


@dataclass(frozen=True)
class EvaluationResult:
    """One evaluation, tied to the checkpoint, the settings and the environment it used."""

    checkpoint: str
    experiment: str
    settings: EvaluationSettings
    summary: EvaluationSummary
    created_at: str
    #: The environment settings the run was actually built with.
    environment: dict[str, Any] = field(default_factory=dict)
    library_versions: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint,
            "experiment": self.experiment,
            "settings": self.settings.to_dict(),
            "environment": dict(self.environment),
            "created_at": self.created_at,
            "library_versions": dict(self.library_versions),
            "metrics": {
                "episodes": self.summary.episodes,
                "average_return": self.summary.average_return,
                "average_length": self.summary.average_length,
                "goals_for": self.summary.goals_for,
                "goals_against": self.summary.goals_against,
                "win_rate": self.summary.win_rate,
                "draw_count": self.summary.draw_count,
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
            goals_against=(
                None if metrics.get("goals_against") is None else int(metrics["goals_against"])
            ),
        )
        return cls(
            checkpoint=str(data.get("checkpoint", "")),
            experiment=str(data.get("experiment", "")),
            settings=EvaluationSettings.from_dict(data.get("settings", {})),
            summary=summary,
            created_at=str(data.get("created_at", "")),
            environment=dict(data.get("environment", {})),
            library_versions=dict(data.get("library_versions", {})),
        )


#: The file that names the result a person marked as the best one. It is not a
#: result itself, so it carries no .json suffix and is never read as one.
BEST_FILE = "BEST"


class ResultStore:
    """The evaluations an experiment has recorded, one file each."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def save(self, result: EvaluationResult) -> Path:
        """Write the result. Two results saved in the same moment never collide."""
        self.directory.mkdir(parents=True, exist_ok=True)
        stem = f"{_file_safe(result.checkpoint)}-{_file_stamp(result.created_at)}"
        path = self.directory / f"{stem}.json"
        counter = 2
        while path.exists():
            path = self.directory / f"{stem}-{counter}.json"
            counter += 1
        temporary = self.directory / f".{path.name}.tmp"
        temporary.write_text(
            json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
        return path

    def paths(self) -> tuple[Path, ...]:
        if not self.directory.is_dir():
            return ()
        return tuple(sorted(entry for entry in self.directory.glob("*.json") if entry.is_file()))

    def results(self) -> tuple[EvaluationResult, ...]:
        return tuple(
            EvaluationResult.from_dict(json.loads(path.read_text(encoding="utf-8")))
            for path in self.paths()
        )

    def for_checkpoint(self, checkpoint: str) -> tuple[EvaluationResult, ...]:
        return tuple(result for result in self.results() if result.checkpoint == checkpoint)

    def entries(self) -> tuple[tuple[Path, EvaluationResult], ...]:
        """Every recorded result with the file it lives in, newest first."""
        found = [
            (path, EvaluationResult.from_dict(json.loads(path.read_text(encoding="utf-8"))))
            for path in self.paths()
        ]
        return tuple(sorted(found, key=lambda item: item[1].created_at, reverse=True))

    def best(self) -> Path | None:
        """The result marked as the best one, or None when nothing is marked."""
        marker = self.directory / BEST_FILE
        if not marker.is_file():
            return None
        name = marker.read_text(encoding="utf-8").strip()
        if not name:
            return None
        path = self.directory / name
        return path if path.is_file() else None

    def mark_best(self, path: str | Path) -> Path:
        """Mark one recorded result as the best. The choice is the person's, not a score."""
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.directory / candidate
        if not candidate.is_file():
            raise EvaluationError(f"{candidate} is not a recorded evaluation result")
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / BEST_FILE).write_text(candidate.name + "\n", encoding="utf-8")
        return candidate

    def clear_best(self) -> None:
        """Forget the marked result. The results themselves stay."""
        marker = self.directory / BEST_FILE
        if marker.is_file():
            marker.unlink()


def _file_safe(name: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in "-_." else "_" for character in name
    )
    return cleaned or "checkpoint"


def _file_stamp(created_at: str) -> str:
    try:
        moment = datetime.fromisoformat(created_at)
    except ValueError:
        moment = datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%S%f")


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
    opponent_policy: Any = None,
    max_steps_per_episode: int = 20_000,
    on_episode: Callable[[int, EvaluationSummary], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> EvaluationSummary:
    """Play the settings' episodes and measure them. Nothing is learned here.

    ``opponent_policy`` drives the cars on the other side: with it, only the agents
    the evaluated policy drives count toward the return and the goals, and the
    opponent's reward is not the learner's.

    Episodes are played one after another in this process, and the seed is applied
    to the process-wide random generators, so two evaluations must not share a
    process: run each one in its own (the evaluation worker does).

    ``on_episode`` hears how far the run has got after each episode, and
    ``should_stop`` is asked between episodes: an evaluation someone cancelled
    raises ``EvaluationCancelled`` instead of returning a half-measured result.
    """
    problems = settings.issues()
    if problems:
        raise EvaluationError("; ".join(problems))

    returns: list[float] = []
    lengths: list[int] = []
    goals_for = 0
    goals_against = 0
    with _seeded(settings.seed):
        observations = environment.reset()
        # The agents the evaluated policy acts for are the side being measured: their
        # reward is the return, and an opponent's reward is not the learner's.
        drivers, evaluated = _sides(environment, observations, policy, opponent_policy)
        teams = _teams_of(environment, evaluated)
        evaluated_team = next(iter(teams)) if teams is not None and len(teams) == 1 else None
        goals_measured = evaluated_team is not None
        for _ in range(settings.episodes):
            total = 0.0
            steps = 0
            while steps < max_steps_per_episode:
                actions = {
                    agent: drivers[agent].act(observation)
                    for agent, observation in observations.items()
                }
                observations, rewards, terminated, truncated = environment.step(actions)
                steps += 1
                total += _total_reward(rewards, evaluated)
                if any(terminated.values()) or any(truncated.values()):
                    break
            returns.append(total)
            lengths.append(steps)
            if goals_measured:
                scoring_team = _scoring_team(environment)
                if scoring_team is not None:
                    if scoring_team == evaluated_team:
                        goals_for += 1
                    else:
                        goals_against += 1
            observations = environment.reset()
            drivers, evaluated = _sides(environment, observations, policy, opponent_policy)
            if on_episode is not None:
                on_episode(
                    len(returns),
                    EvaluationSummary(
                        episodes=settings.episodes,
                        returns=tuple(returns),
                        lengths=tuple(lengths),
                        goals_for=goals_for if goals_measured else None,
                        goals_against=goals_against if goals_measured else None,
                    ),
                )
            if should_stop is not None and should_stop():
                raise EvaluationCancelled(
                    f"the evaluation was cancelled after {len(returns)} of "
                    f"{settings.episodes} episodes"
                )

    return EvaluationSummary(
        episodes=settings.episodes,
        returns=tuple(returns),
        lengths=tuple(lengths),
        goals_for=goals_for if goals_measured else None,
        goals_against=goals_against if goals_measured else None,
    )


class _seeded:
    """Seed the run, and put the caller's random state back afterwards."""

    def __init__(self, seed: int | None) -> None:
        self.seed = seed
        self._python: Any = None
        self._numpy: Any = None

    def __enter__(self) -> None:
        if self.seed is None:
            return
        self._python = random.getstate()
        numpy = _numpy_module()
        if numpy is not None:
            self._numpy = numpy.random.get_state()
            numpy.random.seed(self.seed)
        random.seed(self.seed)

    def __exit__(self, *exc_info: object) -> None:
        if self.seed is None:
            return
        random.setstate(self._python)
        numpy = _numpy_module()
        if self._numpy is not None and numpy is not None:
            numpy.random.set_state(self._numpy)


def _numpy_module() -> Any:
    """The numpy module, or None when it is not installed."""
    try:
        import numpy
    except ImportError:  # pragma: no cover - numpy comes with the environment
        return None
    return numpy


def _total_reward(rewards: Any, evaluated: set[Any]) -> float:
    """The reward this step gave the agents being evaluated, summed over them only."""
    if isinstance(rewards, dict):
        values = [float(value) for agent, value in rewards.items() if agent in evaluated]
        return sum(values) if values else 0.0
    try:
        return float(rewards)
    except (TypeError, ValueError):
        return 0.0


def _sides(
    environment: Any, observations: dict[Any, Any], policy: Any, opponent_policy: Any
) -> tuple[dict[Any, Any], set[Any]]:
    """Which policy drives each agent, and which agents are the ones being evaluated.

    Without an opponent one policy drives everyone and everyone is measured. With
    one, the sides are told apart by the team the environment reports, and the
    lowest team is the side being evaluated: the learner always plays blue.
    """
    if opponent_policy is None:
        return dict.fromkeys(observations, policy), set(observations)
    cars = getattr(getattr(environment, "state", None), "cars", None)
    teams = _teams_of(environment, set(observations))
    if not isinstance(cars, dict) or teams is None or len(teams) < 2:
        raise EvaluationError(
            "the environment does not report two teams, so the opponent's cars cannot be told "
            "apart from the checkpoint being evaluated"
        )
    evaluated_team = min(teams)
    drivers: dict[Any, Any] = {}
    evaluated: set[Any] = set()
    for agent in observations:
        car = cars.get(agent)
        team = getattr(car, "team_num", None)
        if team is None:
            raise EvaluationError(
                "the environment does not report which team an agent plays on, so an opponent "
                "cannot be told apart from the checkpoint being evaluated"
            )
        if int(team) == evaluated_team:
            drivers[agent] = policy
            evaluated.add(agent)
        else:
            drivers[agent] = opponent_policy
    return drivers, evaluated


def _teams_of(environment: Any, agents: set[Any]) -> set[int] | None:
    """Which teams the evaluated agents play on, when the environment says."""
    state = getattr(environment, "state", None)
    cars = getattr(state, "cars", None) if state is not None else None
    if not isinstance(cars, dict):
        return None
    teams: set[int] = set()
    for agent in agents:
        team = getattr(cars.get(agent), "team_num", None)
        if team is None:
            return None
        teams.add(int(team))
    return teams


def _scoring_team(environment: Any) -> int | None:
    """The team the environment says just scored, or None when it says nothing."""
    state = getattr(environment, "state", None)
    if state is None or not getattr(state, "goal_scored", False):
        return None
    team = getattr(state, "scoring_team", None)
    return None if team is None else int(team)
