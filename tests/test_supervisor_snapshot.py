from __future__ import annotations

from datetime import UTC, datetime, timedelta

from rocket_league_ai.communication.messages import Message
from rocket_league_ai.config.models import ExperimentConfig, RewardComponentConfig, RewardConfig, TrainingConfig
from rocket_league_ai.dashboard.models import ProcessInfo, ProcessState, ResourceUsage, Severity, TrainingStatus
from rocket_league_ai.supervisor.snapshot import EventStore, build_snapshot

START = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)


def config() -> ExperimentConfig:
    return ExperimentConfig(
        name="baseline",
        description="a run",
        training=TrainingConfig(target_iterations=1000, parallel_envs=16),
        rewards=RewardConfig(components=(RewardComponentConfig(name="touch", weight=2.0),)),
    )


def process(state: ProcessState) -> ProcessInfo:
    return ProcessInfo(role="trainer", state=state, pid=1234, detail="")


def resources() -> ResourceUsage:
    return ResourceUsage(cpu_percent=12.0, ram_used_gb=1.0, ram_total_gb=8.0)


def snapshot_of(store: EventStore):
    return build_snapshot(
        store,
        config(),
        training_process=process(ProcessState.RUNNING),
        observer_process=process(ProcessState.UNAVAILABLE),
        resources=resources(),
    )


def test_a_run_reports_the_numbers_its_events_carried() -> None:
    store = EventStore()
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START)
    store.apply(
        Message(
            "metrics",
            {"metrics": {"iteration": 5.0, "timesteps": 208.0, "episodes": 1.0, "average_reward": 1.5}},
        ),
        now=START + timedelta(seconds=10),
    )
    store.apply(
        Message(
            "metrics",
            {"metrics": {"iteration": 6.0, "timesteps": 208.0, "episodes": 1.0, "average_reward": 1.7}},
        ),
        now=START + timedelta(seconds=20),
    )

    snapshot = snapshot_of(store)

    assert snapshot.training_status is TrainingStatus.RUNNING
    assert snapshot.ppo_iteration == 6
    assert snapshot.total_environment_steps == 416
    assert snapshot.total_episodes == 2
    assert snapshot.average_training_reward == 1.7
    assert [point.iteration for point in snapshot.reward_history] == [5, 6]
    assert snapshot.elapsed_seconds == 20.0
    assert snapshot.steps_per_second == 416 / 20.0
    assert snapshot.target_iterations == 1000
    assert snapshot.parallel_environments == 16
    assert snapshot.is_demo is False


def test_a_run_that_has_reported_nothing_is_idle_and_claims_no_numbers() -> None:
    snapshot = snapshot_of(EventStore())

    assert snapshot.training_status is TrainingStatus.IDLE
    assert snapshot.ppo_iteration == 0
    assert snapshot.total_environment_steps == 0
    assert snapshot.reward_history == ()
    assert snapshot.eta_seconds is None
    assert snapshot.steps_per_second == 0.0


def test_a_finished_run_reads_completed_and_keeps_its_last_numbers() -> None:
    store = EventStore()
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START)
    store.apply(
        Message("metrics", {"metrics": {"iteration": 1000.0, "timesteps": 100.0}}),
        now=START + timedelta(seconds=5),
    )
    store.apply(
        Message("status", {"status": "completed", "detail": "reached the target iteration"}),
        now=START + timedelta(seconds=6),
    )

    snapshot = snapshot_of(store)

    assert snapshot.training_status is TrainingStatus.COMPLETED
    assert snapshot.ppo_iteration == 1000
    assert snapshot.eta_seconds == 0.0


def test_an_error_and_a_log_reach_the_event_panel_with_their_severity() -> None:
    store = EventStore()
    store.apply(Message("log", {"level": "warning", "source": "trainer", "message": "no writer"}), now=START)
    store.apply(Message("error", {"message": "engine died", "source": "trainer"}), now=START)

    snapshot = snapshot_of(store)

    assert [event.severity for event in snapshot.recent_events] == [Severity.WARNING, Severity.ERROR]
    assert snapshot.recent_events[-1].message == "engine died"


def test_a_checkpoint_event_is_remembered_by_identifier() -> None:
    store = EventStore()
    store.apply(Message("checkpoint_saved", {"checkpoint": "iter-0100", "iteration": 100, "path": "/c/iter-0100"}))

    assert store.checkpoints == ["iter-0100"]


def test_the_reward_description_says_when_nothing_is_configured() -> None:
    empty = build_snapshot(
        EventStore(),
        ExperimentConfig(name="empty"),
        training_process=process(ProcessState.STOPPED),
        observer_process=process(ProcessState.UNAVAILABLE),
        resources=resources(),
    )
    assert "refuses to start" in empty.reward_configuration

    assert snapshot_of(EventStore()).reward_configuration == "touch x2"
