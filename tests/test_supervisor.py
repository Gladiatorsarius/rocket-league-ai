from __future__ import annotations

import signal

import pytest
from rocket_league_ai.communication.messages import encode
from rocket_league_ai.supervisor.process import TransportError, WorkerProcess
from rocket_league_ai.supervisor.supervisor import Supervisor, run_supervised


class FakeTransport:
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


def attach(supervisor: Supervisor, name: str, transport: FakeTransport) -> FakeTransport:
    supervisor.attach(name, WorkerProcess(transport, name=name))
    return transport


def observer_event() -> str:
    return encode(
        "observer_status",
        {
            "state": "playing",
            "detail": "step 10",
            "checkpoint": None,
            "iteration": 3,
            "environment_steps": 40,
            "episodes": 1,
            "playback_speed": 1.0,
            "steps_per_second": 120.0,
            "target_steps_per_second": 120.0,
            "viewer_state": "open",
            "viewer_detail": "window",
        },
    ) + "\n"


def test_events_from_every_worker_come_back_from_one_poll() -> None:
    supervisor = Supervisor()
    attach(supervisor, "trainer", FakeTransport([encode("status", {"status": "running", "detail": "training"}) + "\n"]))
    attach(supervisor, "observer", FakeTransport([observer_event()]))

    events = supervisor.poll()

    assert [event.type for event in events] == ["status", "observer_status"]
    assert supervisor.poll() == []


def test_a_command_reaches_the_named_worker_only() -> None:
    supervisor = Supervisor()
    trainer = attach(supervisor, "trainer", FakeTransport())
    observer = attach(supervisor, "observer", FakeTransport())

    supervisor.send("trainer", "start_training", request_id="r1")

    assert len(trainer.written) == 1
    assert observer.written == []
    with pytest.raises(TransportError, match="no worker named"):
        supervisor.send("evaluator", "start_evaluation")


def test_stop_all_stops_every_worker_it_owns() -> None:
    supervisor = Supervisor()
    trainer = attach(supervisor, "trainer", FakeTransport())
    observer = attach(supervisor, "observer", FakeTransport())

    supervisor.stop_all()

    assert trainer.terminated
    assert observer.terminated
    assert supervisor.stopping
    assert supervisor.running() == {"trainer": False, "observer": False}


def test_leaving_the_context_stops_the_workers() -> None:
    trainer = FakeTransport()
    with Supervisor() as supervisor:
        supervisor.attach("trainer", WorkerProcess(trainer, name="trainer"))
        assert trainer.terminated is False

    assert trainer.terminated is True


def test_an_interrupt_stops_the_workers_before_it_ends_the_process() -> None:
    supervisor = Supervisor()
    trainer = attach(supervisor, "trainer", FakeTransport())
    supervisor.install_signal_handlers()
    handler = signal.getsignal(signal.SIGINT)
    try:
        with pytest.raises(KeyboardInterrupt):
            handler(signal.SIGINT, None)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_DFL)

    assert trainer.terminated is True


def test_run_supervised_stops_the_workers_when_the_body_interrupts() -> None:
    supervisor = Supervisor()
    trainer = attach(supervisor, "trainer", FakeTransport())

    def body() -> int:
        raise KeyboardInterrupt

    assert run_supervised(supervisor, body) == 130
    assert trainer.terminated is True


def test_starting_a_second_worker_under_a_live_name_is_refused() -> None:
    supervisor = Supervisor()
    attach(supervisor, "trainer", FakeTransport())

    with pytest.raises(TransportError, match="already running"):
        supervisor.start("trainer", ["true"])


def test_a_supervisor_that_is_stopping_starts_nothing_new() -> None:
    supervisor = Supervisor()
    supervisor.stop_all()

    with pytest.raises(TransportError, match="is stopping"):
        supervisor.start("trainer", ["true"])
    with pytest.raises(TransportError, match="is stopping"):
        supervisor.attach("trainer", WorkerProcess(FakeTransport()))


def test_attaching_over_a_live_worker_is_refused() -> None:
    supervisor = Supervisor()
    attach(supervisor, "trainer", FakeTransport())

    with pytest.raises(TransportError, match="already running"):
        supervisor.attach("trainer", WorkerProcess(FakeTransport()))


def test_one_worker_that_will_not_stop_does_not_strand_the_others() -> None:
    class Stuck(FakeTransport):
        def terminate(self) -> None:
            raise OSError("cannot signal the process")

    supervisor = Supervisor()
    stuck = attach(supervisor, "stuck", Stuck())
    trainer = attach(supervisor, "trainer", FakeTransport())

    with pytest.raises(TransportError, match="could not stop stuck"):
        supervisor.stop_all()

    assert trainer.terminated is True
    assert stuck.terminated is False
