from __future__ import annotations

import pytest
from rocket_league_ai.communication.messages import decode, encode
from rocket_league_ai.supervisor.process import TransportError, WorkerProcess


class FakeTransport:
    """A worker that says what the test hands it."""

    def __init__(self, lines: list[str] | None = None, exit_code: int | None = None) -> None:
        self.written: list[str] = []
        self._lines = list(lines or [])
        self._exit_code = exit_code
        self.terminated = False
        self.input_closed = False

    def write_line(self, line: str) -> None:
        if self._exit_code is not None:
            raise TransportError("the worker is not accepting messages")
        self.written.append(line)

    def read_lines(self) -> list[str]:
        lines, self._lines = self._lines, []
        return lines

    def poll(self) -> int | None:
        return self._exit_code

    def close_input(self) -> None:
        self.input_closed = True

    def terminate(self) -> None:
        self.terminated = True
        self._exit_code = 0


def test_a_command_is_sent_as_one_protocol_v2_line() -> None:
    transport = FakeTransport()
    worker = WorkerProcess(transport)

    worker.send("start_training", request_id="req-1")

    message = decode(transport.written[0])
    assert message.type == "start_training"
    assert message.request_id == "req-1"


def test_events_are_read_once_and_keep_their_order() -> None:
    transport = FakeTransport(
        [
            encode("status", {"status": "running", "detail": "training"}) + "\n",
            encode("metrics", {"metrics": {"iteration": 1.0}}) + "\n",
        ]
    )
    worker = WorkerProcess(transport)

    events = worker.read()

    assert [event.type for event in events] == ["status", "metrics"]
    assert worker.read() == []


def test_a_worker_that_breaks_the_protocol_is_reported_not_trusted() -> None:
    worker = WorkerProcess(FakeTransport(['{"v": 99, "type": "status", "payload": {}}\n']), name="trainer")

    events = worker.read()

    assert len(events) == 1
    assert events[0].type == "log"
    assert events[0].payload["level"] == "error"
    assert events[0].payload["source"] == "trainer"


def test_a_finished_worker_is_not_running_and_reports_its_code() -> None:
    worker = WorkerProcess(FakeTransport(exit_code=0))

    assert worker.running is False
    assert worker.exit_code == 0


def test_stopping_is_recorded_so_a_clean_exit_is_not_called_a_crash() -> None:
    transport = FakeTransport()
    worker = WorkerProcess(transport)

    assert worker.running is True
    worker.stop()
    worker.stop()

    assert transport.terminated
    assert worker.running is False
    assert worker.exit_code == 0


def test_sending_to_a_worker_that_has_exited_is_an_error() -> None:
    worker = WorkerProcess(FakeTransport(exit_code=3))

    with pytest.raises(TransportError, match="not accepting messages"):
        worker.send("stop_training")


def test_waiting_for_exit_returns_the_code() -> None:
    worker = WorkerProcess(FakeTransport(exit_code=0))
    assert worker.wait_for_exit(timeout=0.2) == 0


def test_stopping_is_readable_not_only_visible_through_terminate() -> None:
    transport = FakeTransport()
    worker = WorkerProcess(transport)

    assert worker.stopped is False
    worker.stop()
    assert worker.stopped is True
    assert worker.exit_code == 0


def test_the_last_words_of_a_worker_that_exited_are_kept() -> None:
    """Events written just before an exit must not be lost with it."""
    transport = FakeTransport([encode("status", {"status": "completed", "detail": "done"}) + "\n"], exit_code=0)
    worker = WorkerProcess(transport)

    assert worker.running is False
    events = worker.read()

    assert [event.payload["status"] for event in events] == ["completed"]


def test_a_real_training_run_is_started_with_the_worker_dialect(monkeypatch) -> None:
    from rocket_league_ai.supervisor.supervisor import Supervisor

    started: dict[str, object] = {}

    def fake_transport(command, cwd=None):
        started["command"] = list(command)
        return FakeTransport()

    monkeypatch.setattr("rocket_league_ai.supervisor.supervisor.ProcessTransport", fake_transport)
    supervisor = Supervisor()

    worker = supervisor.start_training(
        "trainer",
        "experiments/demo/config.json",
        runs_folder="runs",
        processes=2,
        iterations=10,
    )

    command = started["command"]
    assert command[1:4] == ["-m", "rocket_league_ai.training.worker", "--real"]
    assert worker.dialect == "worker"


def test_an_evaluation_is_started_in_its_own_process(monkeypatch) -> None:
    import json

    from rocket_league_ai.supervisor.supervisor import Supervisor

    started: dict[str, object] = {}

    def fake_transport(command, cwd=None):
        started["command"] = list(command)
        return FakeTransport()

    monkeypatch.setattr("rocket_league_ai.supervisor.supervisor.ProcessTransport", fake_transport)
    supervisor = Supervisor()

    worker = supervisor.start_evaluation(
        "evaluation",
        "experiments/demo/config.json",
        "ckpt-0001",
        experiment_root="experiments/demo",
        episodes=5,
        seed=11,
    )

    command = started["command"]
    assert command[1:3] == ["-m", "rocket_league_ai.evaluation.worker"]
    assert command[command.index("--checkpoint") + 1] == "ckpt-0001"
    assert command[command.index("--episodes") + 1] == "5"
    assert command[command.index("--seed") + 1] == "11"
    assert worker.dialect == "evaluation"

    supervisor.cancel_evaluation("evaluation")
    assert json.loads(worker._transport.written[-1]) == {"command": "cancel"}
