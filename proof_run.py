"""A short real training run with the shipped defaults, to prove the numbers work.

It opens a run the way the app does, drives collection rounds until the learner
has updated a few times, and prints the PPO numbers it reports.
"""

from __future__ import annotations

import sys
import time

from rocket_league_ai.config.models import (
    EnvironmentConfig,
    ExperimentConfig,
    RewardComponentConfig,
    RewardConfig,
    TrainingConfig,
)
from rocket_league_ai.training import session

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
PROCESSES = 2


def main() -> int:
    config = ExperimentConfig(
        name="shipped-defaults-proof",
        environment=EnvironmentConfig(team_size=1, spawn_opponents=True, tick_skip=8, max_episode_seconds=20.0),
        training=TrainingConfig(
            target_iterations=100,
            timesteps_per_iteration=2048,
            parallel_envs=PROCESSES,
            device="cpu",
            seed=7,
        ),
        rewards=RewardConfig(
            components=(
                RewardComponentConfig(name="goal", weight=10.0),
                RewardComponentConfig(name="ball_touch", weight=1.0),
                RewardComponentConfig(name="ball_towards_goal", weight=1.0),
            )
        ),
    )

    print("opening the run", flush=True)
    parts = session.open_run(config, runs_folder="/tmp/rl-proof-runs", processes=PROCESSES)
    print("spaces:", parts.spaces.describe(), flush=True)

    started = time.time()
    steps = 0
    updates = 0
    try:
        for index in range(ROUNDS):
            result = parts.backend.run_iteration()
            steps += result.timesteps
            metrics = result.metrics or {}
            interesting = {
                key: round(value, 5)
                for key, value in metrics.items()
                if "Model Updates" in key or "Loss" in key or "Entropy" in key or "KL" in key or "Reward" in key
            }
            if interesting:
                updates += 1
                print(f"round {index + 1} steps {steps}: {interesting}", flush=True)
            if index % 50 == 0:
                print(f"... round {index + 1}, {steps} agent-steps, {time.time() - started:.1f}s", flush=True)
            if updates >= 4:
                print("four rounds with PPO numbers, stopping", flush=True)
                break
    finally:
        parts.close()

    print(f"done: {steps} agent-steps in {time.time() - started:.1f}s, {updates} rounds reported PPO numbers", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
