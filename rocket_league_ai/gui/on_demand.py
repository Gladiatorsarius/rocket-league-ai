"""A dashboard source that starts the real training run only when asked.

Launching the app, or selecting an experiment, must not start a training run: the
worker process is created when the Start command arrives, and not before. Until
then this source reports a snapshot that says so, so the pages have something
honest to show instead of a blank or a stand-in.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from rocket_league_ai.dashboard.models import (
    DashboardEvent,
    DashboardSnapshot,
    ProcessInfo,
    ProcessState,
    ResourceUsage,
    Severity,
    TrainingStatus,
)


class OnDemandTrainingSource:
    """One experiment's run, started by the Start control and by nothing else."""

    live_updates = True
    #: A run can be started and stopped; nothing else is implemented yet.
    supported_commands = frozenset({"start", "stop"})

    def __init__(
        self,
        factory: Callable[[], Any],
        *,
        experiment_name: str = "",
        target_iterations: int = 0,
    ) -> None:
        self._factory = factory
        self._experiment_name = experiment_name
        self._target_iterations = target_iterations
        self._source: Any = None
        self._started = False

    @property
    def running(self) -> bool:
        return self._source is not None

    def snapshot(self) -> DashboardSnapshot:
        """The live run's snapshot once it is started, and a truthful idle one before."""
        if self._source is None:
            return self._idle()
        return self._source.snapshot()

    def send_command(self, command: Any) -> None:
        """Start the run on Start; pass every other command to the run itself."""
        value = getattr(command, "value", command)
        if value == "start" and self._source is None:
            self._source = self._factory()
            self._started = True
            self._source.send_command(command)
            return
        if self._source is None:
            raise RuntimeError("training has not been started yet")
        self._source.send_command(command)

    def close(self) -> None:
        if self._source is not None:
            self._source.close()
            self._source = None

    def _idle(self) -> DashboardSnapshot:
        event = DashboardEvent(
            timestamp=datetime.now(UTC),
            severity=Severity.INFO,
            source="Training",
            message="No run has been started. Press Start to begin training this experiment.",
        )
        return DashboardSnapshot(
            experiment_name=self._experiment_name,
            experiment_description="Nothing has been started yet.",
            training_status=TrainingStatus.IDLE,
            ppo_iteration=0,
            target_iterations=self._target_iterations,
            total_environment_steps=0,
            total_episodes=0,
            elapsed_seconds=0.0,
            eta_seconds=None,
            steps_per_second=0.0,
            parallel_environments=0,
            average_training_reward=None,
            reward_history=(),
            latest_checkpoint=None,
            best_checkpoint=None,
            latest_evaluation=None,
            best_evaluation=None,
            resources=ResourceUsage(),
            training_process=ProcessInfo(
                role="Training",
                state=ProcessState.STOPPED,
                pid=None,
                detail="not started",
            ),
            observer_process=ProcessInfo(
                role="Observer",
                state=ProcessState.UNAVAILABLE,
                pid=None,
                detail="not implemented in this milestone",
            ),
            recent_events=(event,),
            reward_configuration="",
            rewards=(),
            networks=(),
            latest_log_path="",
            unimplemented_sections=("checkpoints", "evaluations", "networks", "rewards", "resources"),
        )


def with_experiment(snapshot: DashboardSnapshot, name: str, target: int) -> DashboardSnapshot:
    """Put an experiment's name and target on a snapshot that came from a worker."""
    return replace(
        snapshot,
        experiment_name=name or snapshot.experiment_name,
        target_iterations=target or snapshot.target_iterations,
    )
