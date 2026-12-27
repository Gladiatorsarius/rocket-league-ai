"""The translation between a worker's protocol and the supervisor's."""

from __future__ import annotations

import pytest
from rocket_league_ai.communication.messages import decode
from rocket_league_ai.communication.protocol import (
    ChartPoint,
    StatsUpdate,
    TrainingStats,
    WorkerStatus,
    encode_stats,
)
from rocket_league_ai.supervisor.process import WorkerProcess
from rocket_league_ai.supervisor.worker_bridge import UnsupportedCommand, WorkerBridge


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


class FakeTransport:
    """Stands in for a worker process, so the bridge is tested where it is used."""

    def __init__(self, lines: list[str]) -> None:
        self.lines = lines
        self.written: list[str] = []

    def write_line(self, line: str) -> None:
        self.written.append(line)

    def read_lines(self) -> list[str]:
        lines, self.lines = self.lines, []
        return lines

    def poll(self) -> int | None:
        return None

    def terminate(self) -> None:
        pass


def test_a_worker_stats_line_reaches_the_supervisor_as_its_own_events() -> None:
    transport = FakeTransport([encode_stats(StatsUpdate(stats=stats(), chart=ChartPoint(7, 0.5)))])
    worker = WorkerProcess(transport, name="trainer", dialect="worker")

    events = worker.read()

    assert [event.type for event in events] == ["status", "metrics"]
    assert events[0].payload["status"] == "running"
    assert "iteration 7" in events[0].payload["detail"]
    metrics = events[1].payload["metrics"]
    assert metrics["iteration"] == 7.0
    assert metrics["timesteps"] == 1400.0
    assert metrics["average_reward"] == 0.5


def test_an_unmeasured_reward_never_reaches_the_supervisor_as_a_number() -> None:
    transport = FakeTransport([encode_stats(StatsUpdate(stats=stats(average_training_reward=None), chart=None))])
    worker = WorkerProcess(transport, name="trainer", dialect="worker")

    metrics = worker.read()[1].payload["metrics"]

    assert "average_reward" not in metrics


def test_running_totals_become_the_deltas_the_supervisor_adds() -> None:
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


def test_a_line_already_in_the_supervisor_protocol_passes_through() -> None:
    from rocket_league_ai.communication.messages import encode

    line = encode("status", {"status": "running", "detail": "already the supervisor's"})

    assert WorkerBridge().events(line) == [line]


def test_a_supervisor_command_reaches_a_worker_that_speaks_the_older_protocol() -> None:
    transport = FakeTransport([])
    worker = WorkerProcess(transport, name="trainer", dialect="worker")

    worker.send("start_training")
    worker.send("stop_training")

    assert transport.written[0].strip() == '{"v":1,"type":"command","command":"start"}'
    assert transport.written[1].strip() == '{"v":1,"type":"command","command":"stop"}'


def test_a_command_the_worker_has_no_instruction_for_is_refused() -> None:
    with pytest.raises(UnsupportedCommand, match="pause_training"):
        WorkerBridge().command("pause_training")
