from __future__ import annotations

import math
from datetime import datetime

from rocket_league_ai.dashboard.models import (
    CheckpointSummary,
    DashboardEvent,
    DashboardSnapshot,
    EvaluationSummary,
    NetworkSummary,
    ProcessInfo,
    ProcessState,
    ResourceUsage,
    RewardComponent,
    RewardPoint,
    Severity,
    TrainingStatus,
)


def _fake_reward_history(final_iteration: int = 1280) -> tuple[RewardPoint, ...]:
    points: list[RewardPoint] = []
    for iteration in range(0, final_iteration + 1, 80):
        progress = iteration / final_iteration
        value = 0.42 + 1.40 * progress**0.55 + 0.06 * math.sin(iteration / 130.0)
        points.append(RewardPoint(iteration=iteration, average_reward=round(value, 3)))
    points[-1] = RewardPoint(iteration=final_iteration, average_reward=1.84)
    return tuple(points)


def build_fake_snapshot() -> DashboardSnapshot:
    """Complete demo snapshot for the dashboard; every value is fake."""
    rewards = (
        RewardComponent(
            name="Goal Reward",
            category="Offensive",
            weight=10.0,
            enabled=True,
            contribution=1.15,
            description="Rewards scoring a goal",
        ),
        RewardComponent(
            name="Ball Touch",
            category="Ball interaction",
            weight=1.0,
            enabled=True,
            contribution=0.31,
            description="Rewards touching the ball",
        ),
        RewardComponent(
            name="Ball Toward Goal",
            category="Offensive",
            weight=2.0,
            enabled=True,
            contribution=0.20,
            description="Rewards moving the ball toward the opponent goal",
        ),
        RewardComponent(
            name="Defensive Positioning",
            category="Defensive",
            weight=1.5,
            enabled=True,
            contribution=0.11,
            description="Rewards useful defensive positioning",
        ),
        RewardComponent(
            name="Aerial Touch",
            category="Mechanics",
            weight=1.0,
            enabled=True,
            contribution=0.07,
            description="Rewards aerial ball contact",
        ),
        RewardComponent(
            name="Boost Efficiency",
            category="Movement",
            weight=0.5,
            enabled=False,
            contribution=0.0,
            description="Rewards economical boost usage",
        ),
    )

    networks = (
        NetworkSummary(
            role="Actor",
            name="DemoActorMLP",
            module_path="rocket_league_ai.ai.networks:build_demo_actor",
            parameter_count=1_284_352,
            observation_dimension=89,
            output_dimension=8,
            action_space="Discrete / LookupTable (8)",
            compatible=True,
            notes="Demo policy network for dashboard preview",
        ),
        NetworkSummary(
            role="Critic",
            name="DemoCriticMLP",
            module_path="rocket_league_ai.ai.networks:build_demo_critic",
            parameter_count=463_745,
            observation_dimension=89,
            output_dimension=1,
            action_space="Value estimate (1)",
            compatible=True,
            notes="Demo value network for dashboard preview",
        ),
    )

    latest_checkpoint = CheckpointSummary(
        identifier="baseline-demo-iter-01250",
        experiment_name="baseline-demo",
        iteration=1250,
        environment_steps=8_320_000,
        saved_at=datetime(2026, 12, 27, 0, 7, 15),
        architecture="DemoActorMLP + DemoCriticMLP",
        path="experiments/baseline-demo/checkpoints/iter_01250.pt",
        file_size_mb=48.6,
        resumable=True,
    )
    best_checkpoint = CheckpointSummary(
        identifier="baseline-demo-iter-01000",
        experiment_name="baseline-demo",
        iteration=1000,
        environment_steps=6_656_000,
        saved_at=datetime(2026, 12, 26, 23, 35, 0),
        architecture="DemoActorMLP + DemoCriticMLP",
        path="experiments/baseline-demo/checkpoints/iter_01000.pt",
        file_size_mb=48.1,
        resumable=True,
        is_best=True,
        notes="Best evaluated win rate: 71.9%",
    )

    latest_evaluation = EvaluationSummary(
        checkpoint_id=latest_checkpoint.identifier,
        evaluated_at=datetime(2026, 12, 27, 0, 9, 30),
        episodes=32,
        win_rate=0.65625,
        goals_for=41,
        goals_against=25,
        average_reward=1.72,
    )
    best_evaluation = EvaluationSummary(
        checkpoint_id=best_checkpoint.identifier,
        evaluated_at=datetime(2026, 12, 26, 23, 48, 0),
        episodes=32,
        win_rate=0.71875,
        goals_for=46,
        goals_against=21,
        average_reward=1.91,
    )

    events = (
        DashboardEvent(
            timestamp=datetime(2026, 12, 27, 0, 9, 31),
            severity=Severity.INFO,
            source="Evaluation",
            message="Checkpoint baseline-demo-iter-01250 evaluated: 65.6% win rate over 32 games.",
            is_demo=True,
        ),
        DashboardEvent(
            timestamp=datetime(2026, 12, 27, 0, 8, 12),
            severity=Severity.INFO,
            source="Training",
            message="Training resumed at PPO iteration 1,280.",
            is_demo=True,
        ),
        DashboardEvent(
            timestamp=datetime(2026, 12, 27, 0, 7, 40),
            severity=Severity.WARNING,
            source="Rewards",
            message="Goal Reward contributes 62.5% of total training reward.",
            is_demo=True,
        ),
        DashboardEvent(
            timestamp=datetime(2026, 12, 27, 0, 7, 16),
            severity=Severity.INFO,
            source="Checkpoints",
            message="Checkpoint baseline-demo-iter-01250 saved and published.",
            is_demo=True,
        ),
        DashboardEvent(
            timestamp=datetime(2026, 12, 27, 0, 5, 2),
            severity=Severity.ERROR,
            source="Observer",
            message="Observer connection timed out; observer restarted independently (training unaffected).",
            is_demo=True,
        ),
    )

    return DashboardSnapshot(
        experiment_name="baseline-demo",
        experiment_description="Demo experiment with simulated values for dashboard development.",
        training_status=TrainingStatus.RUNNING,
        ppo_iteration=1280,
        target_iterations=2000,
        total_environment_steps=8_512_000,
        total_episodes=21_480,
        elapsed_seconds=3 * 3600 + 22 * 60,
        eta_seconds=1 * 3600 + 54 * 60,
        steps_per_second=724.5,
        parallel_environments=32,
        average_training_reward=1.84,
        reward_history=_fake_reward_history(),
        latest_checkpoint=latest_checkpoint,
        best_checkpoint=best_checkpoint,
        latest_evaluation=latest_evaluation,
        best_evaluation=best_evaluation,
        resources=ResourceUsage(
            cpu_percent=63.2,
            ram_used_gb=18.7,
            ram_total_gb=32.0,
            gpu_percent=78.0,
            vram_used_gb=5.4,
            vram_total_gb=12.0,
        ),
        training_process=ProcessInfo(
            role="Training",
            state=ProcessState.RUNNING,
            pid=48213,
            detail="32 worker environments · 1 learner",
        ),
        observer_process=ProcessInfo(
            role="Observer",
            state=ProcessState.RUNNING,
            pid=48277,
            detail="Independent RocketSim observer",
        ),
        recent_events=events,
        reward_configuration="Soccar Baseline v2",
        rewards=rewards,
        networks=networks,
        latest_log_path="logs/training/baseline-demo.log",
        is_demo=True,
    )


class FakeDashboardSource:
    """In-memory source used for the dashboard demo and integration tests."""

    live_updates = False
    #: The fake source answers no commands itself; the window explains that instead.
    supported_commands = frozenset({"start", "pause", "resume", "stop"})

    def __init__(self, snapshot: DashboardSnapshot | None = None) -> None:
        self._snapshot = snapshot if snapshot is not None else build_fake_snapshot()

    def snapshot(self) -> DashboardSnapshot:
        return self._snapshot

    def publish(self, snapshot: DashboardSnapshot) -> None:
        self._snapshot = snapshot
