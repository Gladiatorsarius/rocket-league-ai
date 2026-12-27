"""The environment as an environment process builds it.

rlgym-learn runs each environment in a process of its own and pickles a
zero-argument callable into that process, so the callable can only be plain
configuration plus a module-level function. This module is that function and the
wrapper that binds an experiment's environment and rewards to it.

The reward function is built inside the process, from the reward modules, which
keeps the reward code where it belongs and keeps the parent process from
importing it.
"""

from __future__ import annotations

import functools
from typing import Any

from rocket_league_ai.config.models import EnvironmentConfig, RewardConfig


def create_environment(environment: EnvironmentConfig, rewards: RewardConfig) -> Any:
    """Build one RLGym environment. This runs in the environment's own process."""
    from rocket_league_ai.environment.factory import build_env
    from rocket_league_ai.rewards.registry import build_reward_function

    return build_env(environment, build_reward_function(rewards))


def environment_builder(environment: EnvironmentConfig, rewards: RewardConfig) -> Any:
    """The zero-argument callable the library pickles into each environment process.

    Nothing is built here: the configuration travels as it is, and the reward
    modules are only imported once the process that owns the environment has it.
    """
    return functools.partial(create_environment, environment, rewards)
