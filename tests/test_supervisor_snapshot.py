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
    # Nothing left to do, so the ETA is zero rather than unknown, and the rate it
    # achieved is still reported because that is a measurement.
    assert snapshot.eta_seconds == 0.0
    assert snapshot.steps_per_second > 0.0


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


def test_elapsed_counts_only_time_spent_running() -> None:
    store = EventStore()
    store.apply(Message("status", {"status": "idle", "detail": "not started"}), now=START)
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START + timedelta(seconds=100))
    store.apply(Message("status", {"status": "paused", "detail": "paused"}), now=START + timedelta(seconds=110))
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START + timedelta(seconds=200))
    store.apply(
        Message("metrics", {"metrics": {"iteration": 2.0, "timesteps": 400.0}}),
        now=START + timedelta(seconds=205),
    )

    snapshot = snapshot_of(store)

    # 100s idle, 10s running, 90s paused, 5s running.
    assert snapshot.elapsed_seconds == 15.0
    assert snapshot.steps_per_second == 400.0 / 15.0


def test_a_paused_run_keeps_its_measured_rate_but_gives_no_estimate() -> None:
    store = EventStore()
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START)
    store.apply(
        Message("metrics", {"metrics": {"iteration": 10.0, "timesteps": 2080.0}}),
        now=START + timedelta(seconds=10),
    )
    store.apply(Message("status", {"status": "paused", "detail": "paused"}), now=START + timedelta(seconds=11))

    snapshot = snapshot_of(store)

    # The rate it achieved is a measurement and stays; when it will resume is not
    # known, so there is no estimate.
    assert snapshot.steps_per_second == 2080.0 / 11.0
    assert snapshot.eta_seconds is None


def test_a_new_run_starts_from_zero_again() -> None:
    store = EventStore()
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START)
    store.apply(
        Message("metrics", {"metrics": {"iteration": 40.0, "timesteps": 800.0, "average_reward": 1.2}}),
        now=START + timedelta(seconds=10),
    )

    store.reset(now=START + timedelta(seconds=60))

    assert store.iteration == 0
    assert store.environment_steps == 0
    assert store.reward_history == []
    assert store.average_reward is None
    assert store.elapsed_seconds == 0.0


def test_a_re_sent_iteration_replaces_its_point_instead_of_stacking_one() -> None:
    store = EventStore()
    store.apply(Message("metrics", {"metrics": {"iteration": 3.0, "average_reward": 1.0}}), now=START)
    store.apply(Message("metrics", {"metrics": {"iteration": 3.0, "average_reward": 1.4}}), now=START)

    assert [(point.iteration, point.average_reward) for point in store.reward_history] == [(3, 1.4)]


def test_an_unknown_status_is_reported_rather_than_read_as_idle() -> None:
    store = EventStore()
    store.apply(Message("status", {"status": "warming up", "detail": "?"}), now=START)

    assert store.unknown_statuses == ["warming up"]
    assert snapshot_of(store).recent_events[-1].severity is Severity.WARNING


def test_a_new_run_does_not_mix_its_numbers_with_the_finished_one() -> None:
    store = EventStore()
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START)
    store.apply(
        Message("metrics", {"metrics": {"iteration": 500.0, "timesteps": 10000.0, "average_reward": 1.0}}),
        now=START + timedelta(seconds=50),
    )
    store.apply(
        Message("status", {"status": "completed", "detail": "reached the target iteration"}),
        now=START + timedelta(seconds=51),
    )

    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START + timedelta(seconds=60))
    store.apply(
        Message("metrics", {"metrics": {"iteration": 1.0, "timesteps": 208.0}}),
        now=START + timedelta(seconds=61),
    )

    assert store.iteration == 1
    assert store.environment_steps == 208
    assert store.reward_history == []


def test_an_iteration_going_backwards_resets_the_run() -> None:
    store = EventStore()
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START)
    store.apply(Message("metrics", {"metrics": {"iteration": 40.0, "timesteps": 800.0}}), now=START)
    store.apply(Message("metrics", {"metrics": {"iteration": 2.0, "timesteps": 208.0}}), now=START)

    assert store.iteration == 2
    assert store.environment_steps == 208


def test_unknown_statuses_do_not_grow_without_bound() -> None:
    store = EventStore()
    for index in range(50):
        store.apply(Message("status", {"status": f"odd {index}", "detail": ""}), now=START)

    assert len(store.unknown_statuses) == 20


def test_a_restart_seen_from_a_metrics_event_keeps_the_run_running() -> None:
    """The worker only sends a status when it changes, so a reset must not clear it."""
    store = EventStore()
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START)
    store.apply(
        Message("metrics", {"metrics": {"iteration": 40.0, "timesteps": 800.0}}),
        now=START + timedelta(seconds=10),
    )
    store.apply(
        Message("metrics", {"metrics": {"iteration": 1.0, "timesteps": 208.0}}),
        now=START + timedelta(seconds=20),
    )
    store.apply(
        Message("metrics", {"metrics": {"iteration": 2.0, "timesteps": 208.0}}),
        now=START + timedelta(seconds=25),
    )

    snapshot = snapshot_of(store)

    assert snapshot.training_status is TrainingStatus.RUNNING
    assert snapshot.ppo_iteration == 2
    assert snapshot.total_environment_steps == 416
    # The clock restarted with the new run, so the rate is measured over it.
    assert snapshot.elapsed_seconds == 5.0
    assert snapshot.steps_per_second == 416 / 5.0
    assert snapshot.eta_seconds is not None


def test_a_backwards_iteration_is_explained_in_the_events() -> None:
    store = EventStore()
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START)
    store.apply(Message("metrics", {"metrics": {"iteration": 40.0, "timesteps": 800.0}}), now=START)
    store.apply(Message("metrics", {"metrics": {"iteration": 10.0, "timesteps": 208.0}}), now=START)

    assert "iteration went back from 40 to 10" in store.events[-1].message
    assert store.events[-1].severity is Severity.INFO


def test_a_run_that_has_just_restarted_gives_no_estimate_yet() -> None:
    store = EventStore()
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START)
    store.apply(
        Message("metrics", {"metrics": {"iteration": 40.0, "timesteps": 800.0}}),
        now=START + timedelta(seconds=10),
    )
    store.apply(
        Message("metrics", {"metrics": {"iteration": 1.0, "timesteps": 208.0}}),
        now=START + timedelta(seconds=20),
    )

    snapshot = snapshot_of(store)

    # No time has passed since the restart, so there is no rate to estimate from.
    assert snapshot.elapsed_seconds == 0.0
    assert snapshot.eta_seconds is None


def test_a_restart_while_paused_stays_paused() -> None:
    store = EventStore()
    store.apply(Message("status", {"status": "running", "detail": "training"}), now=START)
    store.apply(Message("metrics", {"metrics": {"iteration": 40.0, "timesteps": 800.0}}), now=START)
    store.apply(Message("status", {"status": "paused", "detail": "paused"}), now=START + timedelta(seconds=5))
    store.apply(
        Message("metrics", {"metrics": {"iteration": 1.0, "timesteps": 208.0}}),
        now=START + timedelta(seconds=9),
    )

    assert store.status is TrainingStatus.PAUSED
    assert store.iteration == 1
