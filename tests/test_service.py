from __future__ import annotations

import io

import pytest
from rocket_league_ai.communication.messages import decode, encode
from rocket_league_ai.supervisor.supervisor import Supervisor
from rocket_league_ai.training.service import TrainerService
from rocket_league_ai.training.trainer import (
    CheckpointRef,
    IterationResult,
    Trainer,
    TrainerState,
)


class FakeBackend:
    def __init__(self, metrics: dict[str, float] | None = None) -> None:
        self._iteration = 0
        self.calls = 0
        self.closed = False
        self._metrics = metrics or {"policy_loss": -0.2}

    @property
    def iteration(self) -> int:
        return self._iteration

    def run_iteration(self) -> IterationResult:
        self._iteration += 1
        self.calls += 1
        return IterationResult(iteration=self._iteration, metrics=dict(self._metrics), timesteps=208)

    def close(self) -> None:
        self.closed = True


def lines(write: io.StringIO) -> list:
    return [decode(line) for line in write.getvalue().splitlines() if line.strip()]


def build(target: int = 3) -> tuple[TrainerService, io.StringIO, Trainer]:
    write = io.StringIO()
    trainer = Trainer(FakeBackend(), target_iterations=target, emit=lambda line: (write.write(line), write.flush()))
    return TrainerService(trainer, write), write, trainer


def feed(service: TrainerService, *messages: str) -> int:
    return service.run(io.StringIO("\n".join(messages) + "\n"))


def test_a_start_command_runs_the_trainer_until_the_pipe_closes() -> None:
    service, write, trainer = build(target=5)

    assert feed(service, encode("start_training")) == 0

    # The pipe closing is a supervisor that went away: the run stops and says so
    # instead of finishing unwatched.
    assert trainer.state is TrainerState.IDLE
    events = lines(write)
    assert events[0].type == "status" and events[0].payload["status"] == "idle"
    statuses = [event.payload["status"] for event in events if event.type == "status"]
    assert statuses == ["idle", "running", "idle"]
    assert [event.payload["metrics"]["iteration"] for event in events if event.type == "metrics"] == [1.0]
    # No checkpoint writer is configured, so the stop says so instead of
    # inventing a checkpoint on the way out.
    assert [event.payload["level"] for event in events if event.type == "log"] == ["warning"]


def test_pause_and_resume_are_acted_on_at_a_boundary() -> None:
    service, write, trainer = build(target=10)
    commands = "\n".join(
        [
            encode("start_training"),
            encode("pause_training"),
            encode("resume_training"),
            encode("stop_training"),
        ]
    )

    service.run(io.StringIO(commands + "\n"))

    statuses = [event.payload["status"] for event in lines(write) if event.type == "status"]
    assert "paused" in statuses
    assert statuses[-1] in {"idle", "completed"}
    assert trainer.state in {TrainerState.IDLE, TrainerState.COMPLETED}


def test_a_command_that_does_not_fit_the_state_is_reported_not_raised() -> None:
    service, write, _ = build()

    feed(service, encode("pause_training"))

    errors = [event.payload for event in lines(write) if event.type == "error"]
    assert errors and "cannot move from idle to paused" in errors[0]["message"]
    assert errors[0]["source"] == "trainer"


def test_an_unsupported_command_is_reported_as_not_handled() -> None:
    service, write, _ = build()

    feed(service, encode("start_observer", {"checkpoint": None, "playback_speed": 1.0}))

    logs = [event.payload for event in lines(write) if event.type == "log"]
    assert logs and "not handled by the training worker" in logs[-1]["message"]


def test_request_metrics_reports_only_what_was_recorded() -> None:
    service, write, _ = build(target=2)

    feed(service, encode("request_metrics"), encode("start_training"), encode("request_metrics"))

    reported = [event.payload["metrics"] for event in lines(write) if event.type == "metrics"]
    assert reported[0] == {}
    assert reported[1]["policy_loss"] == -0.2


def test_a_broken_line_is_reported_as_a_protocol_error() -> None:
    service, write, _ = build()

    feed(service, "{not json")

    errors = [event.payload for event in lines(write) if event.type == "error"]
    assert errors and errors[0]["source"] == "protocol"


def test_a_checkpoint_command_reaches_the_writer() -> None:
    write = io.StringIO()
    published: list[tuple[int, str]] = []

    def writer(iteration: int, note: str) -> CheckpointRef:
        published.append((iteration, note))
        return CheckpointRef(id=f"c{iteration}", path=f"/c/{iteration}")

    trainer = Trainer(
        FakeBackend(),
        target_iterations=1,
        save_checkpoint=writer,
        emit=lambda line: (write.write(line), write.flush()),
    )
    service = TrainerService(trainer, write)

    service.run(io.StringIO(encode("save_checkpoint", {"note": "manual"}) + "\n"))

    assert published == [(0, "manual")]
    assert [event.payload["checkpoint"] for event in lines(write) if event.type == "checkpoint_saved"] == ["c0"]


def test_a_non_finite_metric_is_reported_and_left_out_without_killing_the_worker() -> None:
    write = io.StringIO()
    trainer = Trainer(
        FakeBackend(metrics={"policy_loss": float("nan"), "actor_entropy": 0.5}),
        target_iterations=2,
        emit=lambda line: (write.write(line), write.flush()),
    )
    service = TrainerService(trainer, write)

    service.run(io.StringIO(encode("start_training") + "\n"))

    # The pipe closing is a supervisor that went away, so the run is stopped and
    # what it did is saved, rather than carrying on unwatched.
    assert trainer.state is TrainerState.IDLE
    events = lines(write)
    metrics = [event.payload["metrics"] for event in events if event.type == "metrics"]
    assert metrics[0]["actor_entropy"] == 0.5
    assert "policy_loss" not in metrics[0]
    logs = [event.payload["message"] for event in events if event.type == "log"]
    assert any("policy_loss" in message and "not finite" in message for message in logs)


def test_a_checkpoint_writer_that_fails_is_reported_and_the_run_continues() -> None:
    write = io.StringIO()

    def writer(iteration: int, note: str) -> CheckpointRef:
        raise OSError("the checkpoint disk is full")

    trainer = Trainer(
        FakeBackend(),
        target_iterations=2,
        save_checkpoint=writer,
        emit=lambda line: (write.write(line), write.flush()),
    )
    service = TrainerService(trainer, write)

    service.run(io.StringIO(encode("save_checkpoint", {"note": "manual"}) + "\n" + encode("start_training") + "\n"))

    events = lines(write)
    errors = [event.payload for event in events if event.type == "error"]
    assert errors and "the checkpoint disk is full" in errors[0]["message"]
    # The writer failed, the worker survived, and the run still advanced.
    assert [event for event in events if event.type == "metrics"]


def test_an_explicit_save_without_a_writer_is_an_error_not_a_warning() -> None:
    service, write, _ = build()

    feed(service, encode("save_checkpoint", {"note": "manual"}))

    events = lines(write)
    errors = [event.payload for event in events if event.type == "error"]
    assert errors and "checkpointing is not configured" in errors[0]["message"]
    assert not [event for event in events if event.type == "checkpoint_saved"]


def test_the_backend_is_closed_however_the_loop_ends() -> None:
    service, _write, trainer = build(target=1)
    backend = trainer._backend

    feed(service, encode("start_training"))

    assert backend.closed is True


def test_a_failing_stop_does_not_replace_the_exception_that_ended_the_body() -> None:
    from rocket_league_ai.supervisor.supervisor import run_supervised

    class BadStop(Supervisor):
        def stop_all(self) -> None:
            raise RuntimeError("cannot stop")

    def body() -> int:
        raise ValueError("the real problem")

    with pytest.raises(ValueError, match="the real problem"):
        run_supervised(BadStop(), body)
