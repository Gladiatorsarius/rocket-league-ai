import argparse

import numpy as np

from rlgym.api import RLGym
from rlgym.rocket_league.action_parsers import LookupTableAction
from rlgym.rocket_league.obs_builders import DefaultObs
from rlgym.rocket_league.reward_functions import GoalReward
from rlgym.rocket_league.rlviser import RLViserRenderer
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import (
    FixedTeamSizeMutator,
    KickoffMutator,
    MutatorSequence,
)
from rlbot.agents.base_agent import BaseAgent
import rlviser_py


def build_environment():
    return RLGym(
        state_mutator=MutatorSequence(
            FixedTeamSizeMutator(blue_size=1, orange_size=1),
            KickoffMutator(),
        ),
        obs_builder=DefaultObs(),
        action_parser=LookupTableAction(),
        reward_fn=GoalReward(),
        transition_engine=RocketSimEngine(),
        renderer=RLViserRenderer(),
    )


class SmokeAgent(BaseAgent):
    def get_output(self, packet):
        return super().get_output(packet)


def run_physics(smoke_frames: int = 120):
    rlviser_py.launch()
    env = build_environment()

    try:
        env.reset()
        env.render()

        for _ in range(smoke_frames):
            actions = {agent: np.array([0], dtype=np.int32) for agent in env.agents}
            env.step(actions)
            env.render()
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=120)
    args = parser.parse_args()
    run_physics(args.frames)


if __name__ == "__main__":
    main()
