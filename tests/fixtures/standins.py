"""Test-only stand-ins for the network and reward extension points.

They exist so the pipeline can be exercised end to end in tests. Nothing here is
a real network architecture or a real reward function; the committed source tree
contains no implementation of either.
"""

from __future__ import annotations

from torch import nn

DESCRIPTION = "test stand-in, not a real architecture"


def build_actor(obs_dim: int, action_dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(obs_dim, 16), nn.ReLU(), nn.Linear(16, action_dim))


def build_critic(obs_dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(obs_dim, 16), nn.ReLU(), nn.Linear(16, 1))


class ConstantReward:
    """A reward that always returns the same value, for pipeline tests."""

    name = "constant"
    category = "test"
    description = "constant stand-in reward"
    weight = 1.0

    def __init__(self, weight: float = 1.0, value: float = 0.5) -> None:
        self.weight = weight
        self.value = value

    def __call__(self, state, shared_info) -> float:  # RLGym protocol
        return self.value * self.weight


class ZeroReward:
    """A reward that never fires, so sums can be checked."""

    name = "zero"
    category = "test"
    description = "zero stand-in reward"
    weight = 1.0

    def __init__(self, weight: float = 1.0) -> None:
        self.weight = weight

    def __call__(self, state, shared_info) -> float:  # RLGym protocol
        return 0.0
