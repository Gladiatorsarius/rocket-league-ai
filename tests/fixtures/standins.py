"""Test-only stand-ins for the network and reward extension points.

They exist so the pipeline can be exercised end to end in tests. Nothing here is
a real network architecture or a real reward function; the committed source tree
contains no implementation of either.
"""

from __future__ import annotations

import numpy as np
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


class StandInActionParser:
    """Just enough of RLGym's action parser to read an action space."""

    def __init__(self, action_dim: int = 3) -> None:
        self.action_dim = action_dim

    def get_action_space(self, agent: object) -> tuple:
        return int, self.action_dim


class StandInEnvironment:
    """A test-only environment shaped like an RLGym environment.

    It records what the observer asks of it, so tests can prove the observer
    steps it, renders it and closes it, without RocketSim or a display.
    """

    def __init__(self, *, agents: tuple = ("blue-0",), obs_dim: int = 4, episode_length: int = 3) -> None:
        self._agents = agents
        self.obs_dim = obs_dim
        self.episode_length = episode_length
        self.action_parser = StandInActionParser()
        self.resets = 0
        self.steps: list = []
        self.renders = 0
        self.closed = False
        self.fail_render = False
        self._in_episode = 0

    @property
    def agents(self) -> tuple:
        return self._agents

    def _observation(self) -> dict:
        return {agent: np.zeros(self.obs_dim, dtype=np.float32) for agent in self._agents}

    def reset(self) -> dict:
        self.resets += 1
        self._in_episode = 0
        return self._observation()

    def step(self, actions: dict) -> tuple:
        self.steps.append(dict(actions))
        self._in_episode += 1
        done = self._in_episode >= self.episode_length
        terminated = dict.fromkeys(self._agents, done)
        truncated = dict.fromkeys(self._agents, False)
        return self._observation(), dict.fromkeys(self._agents, 0.0), terminated, truncated

    def render(self) -> None:
        self.renders += 1
        if self.fail_render:
            raise RuntimeError("RLViser stopped answering")

    def close(self) -> None:
        self.closed = True


class StandInPolicy:
    """A test-only policy that records the observations it is given."""

    def __init__(self, action: int = 0) -> None:
        self.action = action
        self.observations: list = []

    def act(self, observation: object) -> int:
        self.observations.append(observation)
        return self.action


class StandInViewer:
    """A test-only viewer: records the lifecycle calls the observer makes."""

    def __init__(self, *, viewer_speed: float | None = None, fail_attach: Exception | None = None) -> None:
        self.events: list = []
        self.speeds: list = []
        self._viewer_speed = viewer_speed
        self._fail_attach = fail_attach
        self._state = "not_launched"
        self._detail = ""

    def attach(self) -> None:
        self.events.append("attach")
        if self._fail_attach is not None:
            raise self._fail_attach
        self._state = "running"
        self._detail = "stand-in viewer running"

    def state(self) -> str:
        return self._state

    def detail(self) -> str:
        return self._detail

    def set_speed(self, speed: float) -> None:
        self.speeds.append(speed)
        self.events.append(f"speed:{speed:g}")

    def viewer_speed(self) -> float | None:
        return self._viewer_speed

    def close(self) -> None:
        self.events.append("close")
        self._state = "not_launched"

