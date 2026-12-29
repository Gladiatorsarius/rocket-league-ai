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


def test_one_action_advances_the_configured_number_of_ticks():
    """tick_skip is carried by the action shape, so this pins it on the engine."""
    import numpy as np

    for tick_skip in (1, 8):
        env = build_env(EnvironmentConfig(tick_skip=tick_skip), reward_function())
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        before = env.state.tick_count
        env.step({agent: np.array([0]) for agent in obs})
        advanced = env.state.tick_count - before
        assert advanced == tick_skip, f"tick_skip {tick_skip} advanced {advanced} ticks"


def test_configured_gravity_reaches_the_engine():
    """Gravity was validated and then dropped; the state carries the multiplier."""
    env = build_env(EnvironmentConfig(gravity=325.0), reward_function())
    env.reset()
    assert env.state.config.gravity == pytest.approx(0.5)


def test_an_action_of_the_wrong_shape_is_refused_not_silently_shortened():
    """A two-entry action used to advance two ticks instead of the configured eight."""
    import numpy as np

    env = build_env(EnvironmentConfig(tick_skip=8), reward_function())
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    with pytest.raises(ValueError, match="shape"):
        env.step({agent: np.array([0, 0]) for agent in obs})


def test_the_environment_builder_survives_the_pickle_the_library_sends_it_through():
    """The library pickles a zero-argument callable into each environment process."""
    import pickle

    from rocket_league_ai.environment.process import create_environment, environment_builder

    builder = environment_builder(
        EnvironmentConfig(),
        RewardConfig(
            components=(RewardComponentConfig(name="constant", weight=1.0, params={"value": 0.5}),),
            search_paths=FIXTURES,
        ),
    )

    restored = pickle.loads(pickle.dumps(builder))

    assert restored.func is create_environment, "the process needs a module-level function, not a closure"
    spaces = probe_spaces(restored())
    assert spaces.action_dim == 90


def test_the_reward_modules_are_only_imported_inside_the_process(tmp_path):
    """Building the callable is cheap; a missing registry is reported where it is used."""
    from rocket_league_ai.environment.process import environment_builder
    from rocket_league_ai.rewards.registry import RewardRegistryError

    builder = environment_builder(EnvironmentConfig(), RewardConfig(search_paths=(str(tmp_path),)))

    with pytest.raises(RewardRegistryError, match="no reward components are registered"):
        builder()
