"""Typed configuration for an experiment.

Everything the GUI can change lives here as a frozen dataclass, so a
configuration a run started with cannot be mutated underneath it. The values are
ordinary data: no Python code is ever stored in a config file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

DEVICES = ("cpu", "cuda")


@dataclass(frozen=True)
class EnvironmentConfig:
    """How the RLGym environment is assembled."""

    obs_builder: str = "default_obs"
    action_parser: str = "lookup_table"
    tick_skip: int = 8
    team_size: int = 1
    spawn_opponents: bool = False
    gravity: float = 650.0
    max_episode_seconds: float = 60.0
    no_touch_timeout_seconds: float = 10.0

    def issues(self) -> list[str]:
        problems: list[str] = []
        if not 1 <= self.tick_skip <= 120:
            problems.append("tick_skip must be between 1 and 120")
        if not 1 <= self.team_size <= 3:
            problems.append("team_size must be between 1 and 3")
        if not 0.0 < self.gravity <= 2000.0:
            problems.append("gravity must be between 0 and 2000")
        if not 1.0 <= self.max_episode_seconds <= 3600.0:
            problems.append("max_episode_seconds must be between 1 and 3600")
        if not 0.0 < self.no_touch_timeout_seconds <= 600.0:
            problems.append("no_touch_timeout_seconds must be between 0 and 600")
        return problems


@dataclass(frozen=True)
class RewardComponentConfig:
    """One configured reward component: which one, how heavy, with what params."""

    name: str
    weight: float = 1.0
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def issues(self) -> list[str]:
        problems: list[str] = []
        if not self.name.strip():
            problems.append("reward component name must not be empty")
        if not math.isfinite(self.weight):
            problems.append(f"reward {self.name!r}: weight must be finite")
        return problems


def package_search_path(directory: str) -> tuple[str, ...]:
    """The package directory a discovery search defaults to.

    Resolved from this file, not from the working directory, so the default
    works whether the app is started from the repository or from anywhere else.
    """
    return (str(Path(__file__).resolve().parent.parent / directory),)


@dataclass(frozen=True)
class RewardConfig:
    components: tuple[RewardComponentConfig, ...] = ()
    #: Defaults to `rocket_league_ai/rewards`, where the owner writes components.
    search_paths: tuple[str, ...] = field(default_factory=lambda: package_search_path("rewards"))

    def enabled_components(self) -> tuple[RewardComponentConfig, ...]:
        return tuple(component for component in self.components if component.enabled)

    def issues(self) -> list[str]:
        problems: list[str] = []
        seen: set[str] = set()
        for component in self.components:
            problems.extend(component.issues())
            if component.name in seen:
                problems.append(f"reward component {component.name!r} is configured twice")
            seen.add(component.name)
        return problems


@dataclass(frozen=True)
class NetworkConfig:
    """Which discovered actor and critic implementation to use, by registry key."""

    actor: str | None = None
    critic: str | None = None
    #: Defaults to `rocket_league_ai/ai`, where the owner writes the networks.
    search_paths: tuple[str, ...] = field(default_factory=lambda: package_search_path("ai"))

    def issues(self) -> list[str]:
        problems: list[str] = []
        for role, key in (("actor", self.actor), ("critic", self.critic)):
            if key is not None and not key.strip():
                problems.append(f"{role} selection must be empty or a registry key")
        return problems


@dataclass(frozen=True)
class PPOConfig:
    """Overrides for the learner's PPO parameters.

    The values belong to whoever writes the training code; this object only
    carries them. Keys are validated against the installed learner's own config
    model, so a typo cannot silently do nothing.
    """

    overrides: dict[str, Any] = field(default_factory=dict)

    def issues(self, known_keys: frozenset[str] | None = None) -> list[str]:
        problems: list[str] = []
        if known_keys is None:
            return problems
        for key in self.overrides:
            if key not in known_keys:
                problems.append(f"unknown PPO parameter {key!r}")
        return problems


@dataclass(frozen=True)
class TrainingConfig:
    target_iterations: int = 1000
    #: Timesteps one learner iteration collects before it updates the networks.
    #:
    #: 2048 is the smallest value that still gives the learner a full batch to
    #: update on, and it is what a default run needs: the learner only updates
    #: once it has collected this many agent-timesteps, and only changes weights
    #: when it has a full `batch_size` of samples (1024 in training/ppo.py). At
    #: the collection rate a 1v1 run reaches on a CPU (a handful of
    #: agent-timesteps per collection round per environment process), a larger
    #: value means the first update arrives after thousands of rounds, and the
    #: run looks like it trains while reporting no PPO numbers at all.
    #: Raising it (8192, 50000) makes each update see more of the game, which is
    #: more stable and much slower to report anything; lowering it (1024) updates
    #: more often and needs `batch_size` lowered with it.
    timesteps_per_iteration: int = 2048
    #: How many environment processes collect in parallel. Each is a separate
    #: RocketSim process, so this is bounded by cores and memory rather than by
    #: the learner. 8 is what a typical desktop runs without the physics
    #: processes competing for the same cores.
    parallel_envs: int = 8
    device: str = "cpu"
    seed: int | None = None
    ppo: PPOConfig = field(default_factory=PPOConfig)
    #: Trajectory processor values: gamma, lmbda, and what shapes the returns.
    trajectory: dict[str, Any] = field(default_factory=dict)

    def issues(self) -> list[str]:
        problems: list[str] = []
        if self.target_iterations < 1:
            problems.append("target_iterations must be at least 1")
        if self.timesteps_per_iteration < 1:
            problems.append("timesteps_per_iteration must be at least 1")
        if not 1 <= self.parallel_envs <= 256:
            problems.append("parallel_envs must be between 1 and 256")
        if self.device not in DEVICES:
            problems.append(f"device must be one of {', '.join(DEVICES)}")
        if self.seed is not None and not 0 <= self.seed < 2**32:
            problems.append("seed must be between 0 and 2**32-1")
        problems.extend(self.ppo.issues())
        return problems


@dataclass(frozen=True)
class CheckpointConfig:
    every_iterations: int = 50
    #: How many of the newest checkpoints a run keeps. The best one is always kept, so
    #: 0 keeps only the best: it is the number kept, not "0 means unlimited".
    keep_latest: int = 10
    directory: str = "checkpoints"

    def issues(self) -> list[str]:
        problems: list[str] = []
        if self.every_iterations < 1:
            problems.append("checkpoint interval must be at least 1 iteration")
        if self.keep_latest < 0:
            problems.append("keep_latest must not be negative")
        if not self.directory.strip():
            problems.append("checkpoint directory must not be empty")
        return problems


@dataclass(frozen=True)
class EvaluationConfig:
    episodes: int = 10
    #: The published checkpoint the evaluated one plays against, or None to play alone.
    #: "none" is accepted as the explicit spelling of None, so an older config keeps
    #: its meaning.
    opponent: str | None = None
    seed: int | None = None
    speed: float = 1.0

    @property
    def opponent_checkpoint(self) -> str | None:
        """The checkpoint to play against, or None when the run is a solo one."""
        name = (self.opponent or "").strip()
        return None if not name or name.lower() == "none" else name

    def issues(self) -> list[str]:
        problems: list[str] = []
        if not 1 <= self.episodes <= 10000:
            problems.append("evaluation episodes must be between 1 and 10000")
        if not 0.1 <= self.speed <= 10.0:
            problems.append("evaluation speed must be between 0.1 and 10")
        if self.seed is not None and not 0 <= self.seed < 2**32:
            problems.append("evaluation seed must be between 0 and 2**32-1")
        return problems


@dataclass(frozen=True)
class ObserverConfig:
    playback_speed: float = 1.0
    checkpoint: str | None = None

    def issues(self) -> list[str]:
        problems: list[str] = []
        if not 0.1 <= self.playback_speed <= 10.0:
            problems.append("observer playback speed must be between 0.1 and 10")
        return problems


@dataclass(frozen=True)
class RLBotConfig:
    """Where the in-game agent plays, and which checkpoint it plays.

    The team and slot are the placement the experiment expects, so the agent can
    report being put somewhere else. No checkpoint means the newest published
    one.
    """

    team: int = 0
    slot: int = 0
    checkpoint: str | None = None

    def issues(self) -> list[str]:
        problems: list[str] = []
        if self.team not in (0, 1):
            problems.append("RLBot team must be 0 (blue) or 1 (orange)")
        if self.slot < 0:
            problems.append("RLBot slot must not be negative")
        if self.checkpoint is not None and not self.checkpoint.strip():
            problems.append("RLBot checkpoint must be empty (newest) or a checkpoint id")
        return problems


@dataclass(frozen=True)
class ExperimentConfig:
    """One experiment: everything a run needs, in one immutable object."""

    name: str
    description: str = ""
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    networks: NetworkConfig = field(default_factory=NetworkConfig)
    checkpoints: CheckpointConfig = field(default_factory=CheckpointConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    observer: ObserverConfig = field(default_factory=ObserverConfig)
    rlbot: RLBotConfig = field(default_factory=RLBotConfig)

    def issues(self) -> list[str]:
        problems: list[str] = []
        if not self.name.strip():
            problems.append("experiment name must not be empty")
        problems.extend(self.environment.issues())
        problems.extend(self.training.issues())
        problems.extend(self.rewards.issues())
        problems.extend(self.networks.issues())
        problems.extend(self.checkpoints.issues())
        problems.extend(self.evaluation.issues())
        problems.extend(self.observer.issues())
        problems.extend(self.rlbot.issues())
        # The learner's own field names are read from the installed learner, so a
        # misspelled PPO key is reported wherever a config is checked, not only
        # where someone remembered to ask.
        from rocket_league_ai.training.ppo import parameter_problems, trajectory_parameter_problems

        problems.extend(parameter_problems(self.training.ppo.overrides))
        problems.extend(trajectory_parameter_problems(self.training.trajectory))
        return problems

    def with_name(self, name: str) -> ExperimentConfig:
        return replace(self, name=name)
