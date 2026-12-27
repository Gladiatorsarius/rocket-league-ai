"""An evaluation process's own events, read as the supervisor's protocol."""

from __future__ import annotations

import json

import pytest
from rocket_league_ai.communication.messages import MessageError, decode
from rocket_league_ai.supervisor.evaluation_bridge import EvaluationBridge
from rocket_league_ai.supervisor.process import WorkerProcess
from rocket_league_ai.supervisor.worker_bridge import UnsupportedCommand


class FakeTransport:
    def __init__(self, lines: list[str]) -> None:
        self.written: list[str] = []
        self._lines = list(lines)

    def write_line(self, line: str) -> None:
        self.written.append(line)

    def read_lines(self) -> list[str]:
        lines, self._lines = self._lines, []
        return lines

    def poll(self) -> int | None:
        return None

    def close_input(self) -> None:
        pass

    def terminate(self) -> None:
        pass


def a_line(**event) -> str:
    return json.dumps(event)


def test_a_line_that_is_not_json_is_a_warning_and_reading_continues() -> None:
    bridge = EvaluationBridge(checkpoint="ckpt-0001")

    first = bridge.events("RLGym: loading arena from C++ (this is not an event)")
    second = bridge.events(a_line(type="evaluation_progress", episodes_done=1, episodes_total=4))

    warning = decode(first[0])
    assert warning.type == "log"
    assert warning.payload["level"] == "warning"
    assert "not an event" in warning.payload["message"]
    assert decode(second[0]).type == "evaluation_progress"


def test_progress_carries_how_far_the_run_has_got() -> None:
    bridge = EvaluationBridge()

    events = [
        decode(line)
        for line in bridge.events(
            a_line(
                type="evaluation_progress",
                checkpoint="ckpt-0001",
                episodes_done=3,
                episodes_total=10,
            )
        )
    ]

    assert events[0].type == "evaluation_progress"
    assert events[0].payload == {"checkpoint": "ckpt-0001", "completed": 3, "total": 10}


def test_the_finished_run_becomes_the_result_the_protocol_names() -> None:
    bridge = EvaluationBridge()

    events = [
        decode(line)
        for line in bridge.events(
            a_line(
                type="evaluation_finished",
                checkpoint="ckpt-0001",
                result={"metrics": {"episodes": 4, "win_rate": 0.5, "average_return": 1.25}},
            )
        )
    ]

    assert events[0].type == "evaluation_result"
    assert events[0].payload["checkpoint"] == "ckpt-0001"
    assert events[0].payload["metrics"]["win_rate"] == 0.5


def test_a_cancelled_run_is_a_log_line_and_a_failure_is_an_error() -> None:
    bridge = EvaluationBridge()

    cancelled = decode(
        bridge.events(a_line(type="evaluation_cancelled", message="cancelled after 2 of 5"))[0]
    )
    failed = decode(bridge.events(a_line(type="evaluation_error", message="no CUDA driver"))[0])

    assert cancelled.type == "log"
    assert "cancelled after 2 of 5" in cancelled.payload["message"]
    assert failed.type == "error"
    assert "no CUDA driver" in failed.payload["message"]


def test_only_cancel_reaches_an_evaluation_process() -> None:
    bridge = EvaluationBridge()

    assert json.loads(bridge.command("cancel_evaluation")) == {"command": "cancel"}
    with pytest.raises(UnsupportedCommand, match="cancel_evaluation"):
        bridge.command("start_training")


def test_a_worker_process_reads_an_evaluation_stream_without_dying_on_noise() -> None:
    transport = FakeTransport(
        [
            "some C++ line from the simulation\n",
            a_line(type="evaluation_progress", episodes_done=1, episodes_total=2) + "\n",
            a_line(type="evaluation_cancelled", message="stopped") + "\n",
        ]
    )
    worker = WorkerProcess(transport, name="evaluation", dialect="evaluation")

    events = worker.read()

    assert [event.type for event in events] == ["log", "evaluation_progress", "log"]
    assert events[0].payload["level"] == "warning"
    assert events[1].payload["completed"] == 1
    with pytest.raises(MessageError):
        decode("some C++ line from the simulation")


def test_every_command_line_ends_with_a_newline() -> None:
    """A worker reads whole lines, so a command without one would never be read."""
    from rocket_league_ai.supervisor.worker_bridge import WorkerBridge

    assert EvaluationBridge().command("cancel_evaluation").endswith("\n")
    assert WorkerBridge().command("stop_training").endswith("\n")


def test_the_start_of_a_run_is_a_log_line_and_not_a_training_status() -> None:
    bridge = EvaluationBridge()

    events = [
        decode(line)
        for line in bridge.events(
            a_line(type="evaluation_started", checkpoint="ckpt-0001", episodes=4, seed=3)
        )
    ]

    assert [event.type for event in events] == ["log"]
    assert events[0].payload["level"] == "info"
    assert "ckpt-0001" in events[0].payload["message"]
