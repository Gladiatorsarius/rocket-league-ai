"""Turning what the workers say into the snapshot the GUI reads.

The events are the record: a status, a metrics point, a checkpoint. This module
keeps them in order and answers the one question the pages ask, which is what is
true right now. Nothing here measures anything itself - the resources, the
process states and the checkpoint summaries are handed in - so a value that could
not be measured stays absent or says unavailable instead of being invented. The
store keeps the checkpoint identifiers it was told about; a summary needs the
file's size and its metadata, which an event does not carry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from rocket_league_ai.communication.messages import Message
from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.dashboard.models import (
    DashboardEvent,
    DashboardSnapshot,
    ProcessInfo,
    ResourceUsage,
    RewardComponent,
    RewardPoint,
    Severity,
    TrainingStatus,
)

#: How many events the pages keep for the log panel.
RECENT_EVENT_LIMIT = 50
#: How many reward points a chart can carry.
REWARD_HISTORY_LIMIT = 5000


def _status_of(value: str) -> TrainingStatus:
    try:
        return TrainingStatus(value)
    except ValueError:
        return TrainingStatus.IDLE


def _severity_of(message_type: str, payload: dict) -> Severity:
    if message_type == "error":
        return Severity.ERROR
    if message_type == "log":
        level = payload.get("level", "info")
        return Severity(level) if level in ("info", "warning", "error") else Severity.INFO
    return Severity.INFO


@dataclass
class EventStore:
    """Everything the workers have reported, in the order they reported it."""

    status: TrainingStatus = TrainingStatus.IDLE
    detail: str = ""
    iteration: int = 0
    environment_steps: int = 0
    episodes: int = 0
    average_reward: float | None = None
    reward_history: list[RewardPoint] = field(default_factory=list)
    #: Identifiers of the checkpoints the worker reported. The summaries the page
    #: shows are handed to `build_snapshot`, because a summary needs the file's
    #: size and its metadata, which the event does not carry.
    checkpoints: list[str] = field(default_factory=list)
    events: list[DashboardEvent] = field(default_factory=list)
    started_at: datetime | None = None
    last_event_at: datetime | None = None
    running_seconds: float = 0.0
    running_since: datetime | None = None
    unknown_statuses: list[str] = field(default_factory=list)

    def reset(self, now: datetime | None = None, *, keep_status: bool = False) -> None:
        """Start over for a new run: the numbers, the history and the clock.

        `keep_status` is for a restart seen from a metrics event rather than a
        status event. The worker only sends a status when it changes, so clearing
        it there would leave a running run reading as idle with no clock at all.
        """
        timestamp = now or datetime.now(UTC)
        was_running = self.status is TrainingStatus.RUNNING
        previous_status = self.status
        keep_events = list(self.events)
        self.__dict__.update(EventStore().__dict__)
        self.events = keep_events
        self.started_at = timestamp
        self.last_event_at = timestamp
        if keep_status:
            # The worker only reports a status when it changes, so a reset must not
            # overwrite the one it last gave: a paused run stays paused.
            self.status = previous_status
            if was_running:
                self.running_since = timestamp

    def _stop_clock(self, timestamp: datetime) -> None:
        if self.running_since is not None:
            self.running_seconds += max(0.0, (timestamp - self.running_since).total_seconds())
            self.running_since = None

    def apply(self, message: Message, *, source: str = "trainer", now: datetime | None = None) -> None:
        """Take one worker event into the record."""
        timestamp = now or datetime.now(UTC)
        payload = message.payload
        if self.started_at is None:
            self.started_at = timestamp
        self.last_event_at = timestamp

        if message.type == "status":
            raw = str(payload.get("status", ""))
            new_status = _status_of(raw)
            if new_status is TrainingStatus.RUNNING and self.status in (
                TrainingStatus.COMPLETED,
                TrainingStatus.FAILED,
                TrainingStatus.IDLE,
            ):
                # A run starting from a finished or idle state is a new run, not
                # a continuation, so the old numbers go.
                self.reset(now=timestamp)
            if raw and new_status is TrainingStatus.IDLE and raw != TrainingStatus.IDLE.value:
                # An unrecognised status is reported, not quietly read as idle.
                if raw not in self.unknown_statuses and len(self.unknown_statuses) < 20:
                    self.unknown_statuses.append(raw)
                self.events.append(
                    DashboardEvent(
                        timestamp=timestamp,
                        severity=Severity.WARNING,
                        source=source,
                        message=f"the worker reported an unknown status {raw!r}",
                    )
                )
            if new_status is TrainingStatus.RUNNING and self.status is not TrainingStatus.RUNNING:
                self.running_since = timestamp
            elif new_status is not TrainingStatus.RUNNING:
                self._stop_clock(timestamp)
            self.status = new_status
            self.detail = str(payload.get("detail", ""))
        elif message.type == "metrics":
            values = payload.get("metrics", {})
            if isinstance(values, dict):
                iteration = values.get("iteration")
                if isinstance(iteration, (int, float)):
                    if int(iteration) < self.iteration:
                        # The counter went backwards: the worker restarted, or a
                        # checkpoint was reloaded. The numbers belong to the new
                        # run, but the status and the clock are still the
                        # worker's to report, so they are kept.
                        previous = self.iteration
                        self.reset(now=timestamp, keep_status=True)
                        self.events.append(
                            DashboardEvent(
                                timestamp=timestamp,
                                severity=Severity.INFO,
                                source=source,
                                message=(
                                    f"iteration went back from {previous} to {int(iteration)}; "
                                    "counting this run from the new iteration"
                                ),
                            )
                        )
                    self.iteration = int(iteration)
                steps = values.get("timesteps")
                if isinstance(steps, (int, float)):
                    self.environment_steps += int(steps)
                episodes = values.get("episodes")
                if isinstance(episodes, (int, float)):
                    self.episodes += int(episodes)
                reward = values.get("average_reward")
                if isinstance(reward, (int, float)):
                    self.average_reward = float(reward)
                    point = RewardPoint(iteration=self.iteration, average_reward=float(reward))
                    # A re-sent iteration replaces its point instead of stacking a
                    # second one, so a re-read log cannot bend the chart.
                    for index, existing in enumerate(self.reward_history):
                        if existing.iteration == point.iteration:
                            self.reward_history[index] = point
                            break
                    else:
                        self.reward_history.append(point)
                    if len(self.reward_history) > REWARD_HISTORY_LIMIT:
                        del self.reward_history[:-REWARD_HISTORY_LIMIT]
        elif message.type == "checkpoint_saved":
            identifier = payload.get("checkpoint")
            if isinstance(identifier, str):
                self.checkpoints.append(identifier)
        elif message.type in ("log", "error"):
            self.events.append(
                DashboardEvent(
                    timestamp=timestamp,
                    severity=_severity_of(message.type, payload),
                    source=str(payload.get("source", source)),
                    message=str(payload.get("message", "")),
                )
            )
        if len(self.events) > RECENT_EVENT_LIMIT:
            self.events = self.events[-RECENT_EVENT_LIMIT:]

    @property
    def elapsed_seconds(self) -> float:
        """Time spent running, with idle and paused time left out."""
        running = self.running_seconds
        if self.running_since is not None and self.last_event_at is not None:
            running += max(0.0, (self.last_event_at - self.running_since).total_seconds())
        return running

    @property
    def steps_per_second(self) -> float:
        """Steps per second spent running, whatever the run is doing now.

        This measures what happened rather than predicting, so a paused or
        finished run still reports the rate it achieved.
        """
        elapsed = self.elapsed_seconds
        return self.environment_steps / elapsed if elapsed > 0 else 0.0


def build_snapshot(
    store: EventStore,
    config: ExperimentConfig,
    *,
    training_process: ProcessInfo,
    observer_process: ProcessInfo,
    resources: ResourceUsage,
    latest_checkpoint: object | None = None,
    best_checkpoint: object | None = None,
    latest_evaluation: object | None = None,
    best_evaluation: object | None = None,
) -> DashboardSnapshot:
    """The snapshot the pages read, built from the record and the configuration."""
    target = config.training.target_iterations
    remaining = max(0, target - store.iteration)
    if store.iteration <= 0:
        # Nothing has run yet, so there is no rate to estimate from.
        eta = None
    elif remaining == 0:
        # Nothing left to do, so nothing left to wait for.
        eta = 0.0
    elif store.elapsed_seconds <= 0:
        # A run that has just started has no rate yet, so no estimate either.
        eta = None
    elif store.status is not TrainingStatus.RUNNING:
        # A paused run does not know when it will resume, so it gives no estimate.
        eta = None
    else:
        eta = remaining / (store.iteration / max(store.elapsed_seconds, 1e-9))
    return DashboardSnapshot(
        experiment_name=config.name,
        experiment_description=config.description,
        training_status=store.status,
        ppo_iteration=store.iteration,
        target_iterations=target,
        total_environment_steps=store.environment_steps,
        total_episodes=store.episodes,
        elapsed_seconds=store.elapsed_seconds,
        eta_seconds=eta,
        steps_per_second=store.steps_per_second,
        parallel_environments=config.training.parallel_envs,
        average_training_reward=store.average_reward if store.average_reward is not None else 0.0,
        reward_history=tuple(store.reward_history),
        latest_checkpoint=latest_checkpoint,  # type: ignore[arg-type]
        best_checkpoint=best_checkpoint,  # type: ignore[arg-type]
        latest_evaluation=latest_evaluation,  # type: ignore[arg-type]
        best_evaluation=best_evaluation,  # type: ignore[arg-type]
        resources=resources,
        training_process=training_process,
        observer_process=observer_process,
        recent_events=tuple(store.events),
        reward_configuration=_describe_rewards(config),
        rewards=tuple(
            RewardComponent(
                name=component.name,
                category="",
                weight=component.weight,
                enabled=component.enabled,
                contribution=0.0,
                description="",
            )
            for component in config.rewards.components
        ),
        networks=(),
        latest_log_path="",
        is_demo=False,
        demo_sections=(),
    )


def _describe_rewards(config: ExperimentConfig) -> str:
    enabled = config.rewards.enabled_components()
    if not enabled:
        return "no reward component is configured, and training refuses to start without one"
    return ", ".join(f"{component.name} x{component.weight:g}" for component in enabled)
