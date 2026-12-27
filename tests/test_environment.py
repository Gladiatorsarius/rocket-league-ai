from __future__ import annotations

import pytest
from rocket_league_ai.config.models import EnvironmentConfig, RewardComponentConfig, RewardConfig
from rocket_league_ai.environment.factory import (
    EnvironmentError,
    build_env,
    probe_spaces,
    validate_environment,
)
from rocket_league_ai.rewards.registry import build_reward_function

FIXTURES = ("tests/fixtures",)


def reward_function():
    return build_reward_function(
        RewardConfig(
            components=(RewardComponentConfig(name="constant", weight=1.0, params={"value": 0.5}),),
            search_paths=FIXTURES,
        )
    )


def test_the_environment_assembles_and_reports_its_spaces():
    spaces = validate_environment(EnvironmentConfig(), reward_function())
    assert spaces.obs_dim > 0
    assert spaces.action_dim == 90  # the lookup table's discrete action count
    assert spaces.action_space_type == "discrete"
    assert "obs" in spaces.describe()


def test_spaces_are_read_from_a_real_reset_not_guessed():
    env = build_env(EnvironmentConfig(team_size=2), reward_function())
    spaces = probe_spaces(env)
    assert spaces.obs_dim > 0
    assert spaces.action_dim == 90


def test_an_invalid_configuration_is_refused_before_anything_is_built():
    with pytest.raises(EnvironmentError, match="tick_skip"):
        validate_environment(EnvironmentConfig(tick_skip=0), reward_function())


def test_unknown_components_are_named_in_the_error():
    with pytest.raises(EnvironmentError, match="unknown observation builder"):
        validate_environment(EnvironmentConfig(obs_builder="fancy"), reward_function())
    with pytest.raises(EnvironmentError, match="unknown action parser"):
        validate_environment(EnvironmentConfig(action_parser="continuous"), reward_function())
