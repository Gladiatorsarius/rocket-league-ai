"""Assembly of the RLGym environment from an environment configuration.

This module only wires the pieces together. The reward function comes from the
reward registry, and the observation builder, action parser, mutators and
conditions are the ones the installed rlgym-rocket-league provides, chosen by the
names in the configuration. Nothing here defines reward or network behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rocket_league_ai.config.models import EnvironmentConfig
from rocket_league_ai.environment.mutators import GravityMutator
from rocket_league_ai.environment.training_packs import TrainingPack, TrainingPackMutator

#: How many cars per team every observation is sized for. A run can start
#: episodes with fewer cars than this, so the same network plays a drill with one
#: car and a 3v3 match, and a checkpoint stays usable when the layout changes.
OBSERVATION_CARS_PER_TEAM = 3


class EnvironmentError(RuntimeError):
    """The environment could not be assembled or validated."""


@dataclass(frozen=True)
class EnvironmentSpaces:
    """The dimensions a network has to match."""

    obs_dim: int
    action_dim: int
    action_space_type: str

    def describe(self) -> str:
        return f"obs {self.obs_dim}, action {self.action_dim} ({self.action_space_type})"


def _require_rlgym() -> dict[str, Any]:
    try:
        from rlgym.api import RLGym
        from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
        from rlgym.rocket_league.done_conditions import (
            AnyCondition,
            GoalCondition,
            NoTouchTimeoutCondition,
            TimeoutCondition,
        )
        from rlgym.rocket_league.obs_builders import DefaultObs
        from rlgym.rocket_league.sim import RocketSimEngine
        from rlgym.rocket_league.state_mutators import (
            FixedTeamSizeMutator,
            KickoffMutator,
            MutatorSequence,
        )
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise EnvironmentError(f"rlgym-rocket-league is not available: {exc}") from exc
    return {
        "RLGym": RLGym,
        "LookupTableAction": LookupTableAction,
        "RepeatAction": RepeatAction,
        "AnyCondition": AnyCondition,
        "GoalCondition": GoalCondition,
        "NoTouchTimeoutCondition": NoTouchTimeoutCondition,
        "TimeoutCondition": TimeoutCondition,
        "DefaultObs": DefaultObs,
        "RocketSimEngine": RocketSimEngine,
        "FixedTeamSizeMutator": FixedTeamSizeMutator,
        "KickoffMutator": KickoffMutator,
        "MutatorSequence": MutatorSequence,
    }


def build_env(
    config: EnvironmentConfig,
    reward_fn: Any,
    *,
    renderer: Any = None,
    packs: tuple[TrainingPack, ...] = (),
) -> Any:
    """Build the RLGym environment the configuration describes.

    ``renderer`` is passed straight to RLGym. The observer uses it to attach its
    own viewer after the snapshot has been validated; everything else leaves it
    unset.

    ``packs`` are the starting setups a training run mixes. Without them every
    episode starts at a kickoff with the configured team sizes, which is what
    evaluation and the observer need: they compare or watch a checkpoint and the
    start has to be the same every time.
    """
    pieces = _require_rlgym()
    if config.obs_builder != "default_obs":
        raise EnvironmentError(f"unknown observation builder {config.obs_builder!r}")
    if config.action_parser != "lookup_table":
        raise EnvironmentError(f"unknown action parser {config.action_parser!r}")

    team_size = config.team_size
    opponents = team_size if config.spawn_opponents else 0
    obs_builder = pieces["DefaultObs"](zero_padding=OBSERVATION_CARS_PER_TEAM)
    if packs:
        start = TrainingPackMutator(packs, pieces["FixedTeamSizeMutator"])
    else:
        start = pieces["MutatorSequence"](
            pieces["FixedTeamSizeMutator"](blue_size=team_size, orange_size=opponents),
            pieces["KickoffMutator"](),
        )
    state_mutator = pieces["MutatorSequence"](start, GravityMutator(config.gravity))
    truncation = pieces["AnyCondition"](
        pieces["TimeoutCondition"](config.max_episode_seconds),
        pieces["NoTouchTimeoutCondition"](config.no_touch_timeout_seconds),
    )
    return pieces["RLGym"](
        state_mutator=state_mutator,
        obs_builder=obs_builder,
        action_parser=pieces["RepeatAction"](pieces["LookupTableAction"](), repeats=config.tick_skip),
        reward_fn=reward_fn,
        transition_engine=pieces["RocketSimEngine"](rlbot_delay=True),
        termination_cond=pieces["GoalCondition"](),
        truncation_cond=truncation,
        renderer=renderer,
    )


def probe_spaces(env: Any) -> EnvironmentSpaces:
    """Reset the environment once and read the spaces a network must match."""
    observations = env.reset()
    if not observations:
        raise EnvironmentError("the environment produced no agents on reset")
    agent = next(iter(observations))
    obs = observations[agent]
    try:
        obs_dim = int(obs.shape[-1])
    except AttributeError as exc:
        raise EnvironmentError(f"observations are not an array with a shape: {type(obs)}") from exc
    action_space = env.action_parser.get_action_space(agent)
    if not isinstance(action_space, tuple) or len(action_space) != 2:
        raise EnvironmentError(f"unexpected action space {action_space!r}")
    return EnvironmentSpaces(obs_dim=obs_dim, action_dim=int(action_space[1]), action_space_type=str(action_space[0]))


def validate_environment(config: EnvironmentConfig, reward_fn: Any) -> EnvironmentSpaces:
    """Build the environment and check that its spaces are usable, or raise."""
    issues = config.issues()
    if issues:
        raise EnvironmentError("; ".join(issues))
    env = build_env(config, reward_fn)
    spaces = probe_spaces(env)
    if spaces.obs_dim < 1:
        raise EnvironmentError(f"observation dimension {spaces.obs_dim} is not usable")
    if spaces.action_dim < 1:
        raise EnvironmentError(f"action dimension {spaces.action_dim} is not usable")
    return spaces
