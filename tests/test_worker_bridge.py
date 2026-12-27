"""The translation from a worker's protocol to the supervisor's."""

from __future__ import annotations

import pytest
from rocket_league_ai.communication.messages import decode
from rocket_league_ai.communication.protocol import (
    ChartPoint,
    ProtocolError,
    StatsUpdate,
    TrainingStats,
    WorkerStatus,
    encode_stats,
)
from rocket_league_ai.supervisor.worker_bridge import (
    describe_failure,
    error_event,
    metrics_of,
    to_events,
    translate_line,
)


def stats(**overrides) -> TrainingStats:
    values = {
        "status": WorkerStatus.RUNNING,
        "ppo_iteration": 7,
        "total_environment_steps": 1400,
        "total_episodes": 12,
        "elapsed_seconds": 3.5,
        "eta_seconds": 10.0,
        "steps_per_second": 400.0,
        "average_training_reward": 0.5,
        "parallel_environments": 2,
    }
    values.update(overrides)
    return TrainingStats(**values)


def test_a_stats_line_becomes_a_status_event_and_a_metrics_event():
    update = StatsUpdate(stats=stats(), chart=ChartPoint(iteration=7, average_reward=0.5))

    events = to_events(update)

    assert [decode(event).type for event in events] == ["status", "metrics"]
    status = decode(events[0])
    assert status.payload["status"] == "running"
    assert "iteration 7" in status.payload["detail"]
    metrics = decode(events[1]).payload["metrics"]
    assert metrics["ppo_iteration"] == 7
    assert metrics["average_training_reward"] == 0.5
    assert metrics["steps_per_second"] == 400.0


def test_an_unmeasured_reward_is_left_out_rather_than_reported_as_zero():
    measured = metrics_of(StatsUpdate(stats=stats(average_training_reward=None), chart=None))

    assert "average_training_reward" not in measured
    assert measured["total_environment_steps"] == 1400


def test_a_worker_line_is_translated_without_the_supervisor_learning_its_dialect():
    line = encode_stats(StatsUpdate(stats=stats(status=WorkerStatus.COMPLETED), chart=None))

    events = translate_line(line)

    assert decode(events[0]).payload["status"] == "completed"


def test_a_line_the_supervisor_cannot_read_is_reported_as_an_error():
    with pytest.raises(ProtocolError):
        translate_line("not a protocol line")

    event = decode(error_event(describe_failure(ProtocolError("bad line"))))
    assert event.type == "error"
    assert "could not read" in event.payload["message"]


def test_the_bridge_turns_running_totals_into_the_deltas_the_supervisor_adds():
    from rocket_league_ai.supervisor.worker_bridge import WorkerBridge

    bridge = WorkerBridge()
    first = bridge.events(
        encode_stats(StatsUpdate(stats=stats(total_environment_steps=100, total_episodes=4), chart=None))
    )
    second = bridge.events(
        encode_stats(StatsUpdate(stats=stats(total_environment_steps=160, total_episodes=6), chart=None))
    )

    first_metrics = decode(first[1]).payload["metrics"]
    second_metrics = decode(second[1]).payload["metrics"]
    assert (first_metrics["timesteps"], first_metrics["episodes"]) == (100.0, 4.0)
    assert (second_metrics["timesteps"], second_metrics["episodes"]) == (60.0, 2.0)


def test_a_line_already_in_the_supervisor_protocol_passes_through():
    from rocket_league_ai.communication.messages import encode
    from rocket_league_ai.supervisor.worker_bridge import WorkerBridge

    line = encode("status", {"status": "running", "detail": "already the supervisor's"})

    assert WorkerBridge().events(line) == [line]
