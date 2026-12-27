"""Check, in a real RocketSim environment, that a goal is seen and ends the episode.

The Evaluation page shows a win rate only if this passes. The check builds the
environment an experiment configures, puts the ball past the goal line, steps
once, and reports what the environment said: whether the episode was terminated,
whether the state says a goal was scored, and which team it credits.

Run it by hand:

    python scripts/check_goal_measurement.py --config experiments/demo/config.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from rocket_league_ai.config.io import load_config
from rocket_league_ai.environment.factory import build_env
from rocket_league_ai.rewards.registry import build_reward_function


def check(config_path: Path) -> int:
    from rlgym.rocket_league.common_values import GOAL_THRESHOLD, ORANGE_TEAM

    config = load_config(config_path)
    environment = build_env(config.environment, build_reward_function(config.rewards))
    try:
        observations = environment.reset()
        print(f"agents on reset: {sorted(map(str, observations))}")

        state = environment.state
        for agent, car in state.cars.items():
            print(f"car {agent}: team {car.team_num}")
        # Put the ball past the goal line at the orange end, where blue scores. The line
        # is GOAL_THRESHOLD, not the back wall: a ball resting short of it is no goal.
        state.ball.position = np.array([0.0, GOAL_THRESHOLD + 5.0, 92.75], dtype=np.float32)
        state.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)
        environment.set_state(state)

        print(f"ball after set_state: {environment.state.ball.position}")
        actions = {agent: np.zeros(1, dtype=np.int64) for agent in observations}
        _, rewards, terminated, truncated = environment.step(actions)

        print(f"ball after the step: {environment.state.ball.position}")
        print(f"terminated: {terminated}")
        print(f"truncated: {truncated}")
        print(f"goal_scored: {environment.state.goal_scored}")
        print(f"scoring_team: {environment.state.scoring_team}")

        ended = any(terminated.values())
        scored = bool(environment.state.goal_scored)
        team = environment.state.scoring_team
        if not ended:
            print("FAIL: the episode did not end on the goal, so goals would be missed")
            return 1
        if not scored:
            print("FAIL: the episode ended but the state does not report the goal")
            return 1
        if team is None:
            print("FAIL: the goal was not credited to a team")
            return 1
        print(f"PASS: the goal ended the episode and is credited to team {team}")
        print(f"blue scored: {team != ORANGE_TEAM}")
        print(f"rewards on the goal step: {rewards}")
        return 0
    finally:
        environment.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="the experiment's config.json")
    arguments = parser.parse_args(argv)
    return check(Path(arguments.config))


if __name__ == "__main__":
    sys.exit(main())
