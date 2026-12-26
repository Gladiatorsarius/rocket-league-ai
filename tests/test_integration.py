import importlib

import numpy as np


def test_rlgym_rlviser_rocketsim_imports():
    rlgym = importlib.import_module("rlgym")
    rocketsim = importlib.import_module("RocketSim")
    rlviser = importlib.import_module("rlviser_py")

    assert rlgym is not None
    assert rocketsim.GameMode.SOCCAR is not None
    assert callable(rlviser.render)


def test_rlbot_agent_base_imports():
    from rlbot.agents.base_agent import BaseAgent

    class SmokeAgent(BaseAgent):
        def get_output(self, packet):
            return super().get_output(packet)

    assert SmokeAgent is not None


def test_rlgym_can_reset_and_step():
    from smoke_test import build_environment

    env = build_environment()
    try:
        env.reset()
        assert len(env.agents) == 2
        assert env.state is not None

        actions = {agent: np.array([0], dtype=np.int32) for agent in env.agents}
        observations, rewards, terminated, truncated = env.step(actions)

        assert set(observations) == set(env.agents)
        assert set(rewards) == set(env.agents)
        assert set(terminated) == set(env.agents)
        assert set(truncated) == set(env.agents)
    finally:
        env.close()
