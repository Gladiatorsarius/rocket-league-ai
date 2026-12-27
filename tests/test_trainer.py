from __future__ import annotations

import pytest
from rocket_league_ai.communication.messages import decode
from rocket_league_ai.training.metrics import TRAINING
from rocket_league_ai.training.trainer import (
    CheckpointRef,
    IterationResult,
    Trainer,
    TrainerError,
    TrainerState,
)


class FakeBackend:
    """A backend that learns nothing and counts what it was asked to do."""

    def __init__(self, on_iteration=None, fail_at: int | None = None) -> None:
        self._iteration = 0
        self.calls = 0
        self.closed = False
        self._on_iteration = on_iteration
        self._fail_at = fail_at

    @property
    def iteration(self) -> int:
        return self._iteration

    def run_iteration(self) -> IterationResult:
        self._iteration += 1
        self.calls += 1
        if self._fail_at is not None and self._iteration == self._fail_at:
            raise RuntimeError("engine died")
        if self._on_iteration is not None:
            self._on_iteration(self._iteration)
        return IterationResult(
            iteration=self._iteration,
            metrics={"average_reward": 1.0 + 0.1 * self._iteration, "policy_loss": -0.2},
            timesteps=208,
            episodes=1,
        )

    def close(self) -> None:
        self.closed = True


class Lines:
    """Collects the encoded protocol lines a trainer emits."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, line: str) -> None:
        self.lines.append(line)

    def of_type(self, message_type: str) -> list[dict]:
        return [decode(line).payload for line in self.lines if decode(line).type == message_type]


def make_trainer(backend, **kwargs) -> tuple[Trainer, Lines]:
    lines = Lines()
    trainer = Trainer(backend, target_iterations=kwargs.pop("target_iterations", 4), emit=lines, **kwargs)
    return trainer, lines


def test_run_to_the_target_completes_and_records_every_iteration() -> None:
    backend = FakeBackend()
    trainer, lines = make_trainer(backend)

    trainer.start()
    assert trainer.run() == 4

    assert trainer.state is TrainerState.COMPLETED
    assert trainer.metrics.kind == TRAINING
    assert [sample.iteration for sample in trainer.metrics.samples] == [1, 2, 3, 4]
    assert trainer.metrics.summary("average_reward").last == pytest.approx(1.4)
    assert [payload["status"] for payload in lines.of_type("status")] == ["running", "completed"]


def test_pause_takes_effect_at_the_next_iteration_boundary() -> None:
    trainer: Trainer | None = None
    backend = FakeBackend()
    backend._on_iteration = lambda iteration: trainer.pause() if iteration == 2 else None
    trainer, lines = make_trainer(backend)

    trainer.start()
    assert trainer.run() == 2

    assert trainer.state is TrainerState.PAUSED
    assert backend.iteration == 2
    assert len(trainer.metrics) == 2
    assert lines.of_type("status")[-1]["status"] == "paused"


def test_resume_continues_from_the_backend_iteration() -> None:
    trainer: Trainer | None = None
    backend = FakeBackend()
    backend._on_iteration = lambda iteration: trainer.pause() if iteration == 2 else None
    trainer, _ = make_trainer(backend)

    trainer.start()
    trainer.run()
    trainer.resume()
    assert trainer.run() == 2

    assert trainer.state is TrainerState.COMPLETED
    assert [sample.iteration for sample in trainer.metrics.samples] == [1, 2, 3, 4]


def test_stop_from_running_returns_to_idle_and_runs_nothing_more() -> None:
    trainer: Trainer | None = None
    backend = FakeBackend()
    backend._on_iteration = lambda iteration: trainer.stop() if iteration == 1 else None
    trainer, _ = make_trainer(backend)

    trainer.start()
    assert trainer.run() == 1

    assert trainer.state is TrainerState.IDLE
    assert trainer.detail == "stopped"
    assert backend.calls == 1


def test_checkpoints_are_published_on_cadence_and_on_completion() -> None:
    published: list[tuple[int, str]] = []

    def writer(iteration: int, note: str) -> CheckpointRef:
        published.append((iteration, note))
        return CheckpointRef(id=f"iter-{iteration:04d}", path=f"/checkpoints/iter-{iteration:04d}")

    trainer, lines = make_trainer(FakeBackend(), save_checkpoint=writer, save_every=2)

    trainer.start()
    trainer.run()

    assert published == [(2, "iteration 2"), (4, "final")]
    saved = lines.of_type("checkpoint_saved")
    assert [payload["checkpoint"] for payload in saved] == ["iter-0002", "iter-0004"]
    assert saved[0]["iteration"] == 2


def test_saving_without_a_writer_reports_instead_of_inventing_a_checkpoint() -> None:
    trainer, lines = make_trainer(FakeBackend())

    assert trainer.save("manual") is None
    assert lines.of_type("checkpoint_saved") == []
    assert lines.of_type("log")[-1]["level"] == "warning"


def test_a_backend_failure_fails_the_run_and_is_reported() -> None:
    trainer, lines = make_trainer(FakeBackend(fail_at=2))

    trainer.start()
    with pytest.raises(RuntimeError, match="engine died"):
        trainer.run()

    assert trainer.state is TrainerState.FAILED
    assert lines.of_type("error")[-1] == {"message": "engine died", "source": "trainer"}
    assert len(trainer.metrics) == 1


def test_control_requests_that_do_not_fit_the_state_are_refused() -> None:
    trainer, _ = make_trainer(FakeBackend())

    with pytest.raises(TrainerError, match="cannot move from idle to paused"):
        trainer.pause()
    with pytest.raises(TrainerError, match="cannot move from idle to running"):
        trainer.resume()

    trainer.start()
    with pytest.raises(TrainerError, match="cannot move from running to running"):
        trainer.start()

    trainer.stop()
    trainer.start()
    trainer.run()
    with pytest.raises(TrainerError, match="cannot move from completed to running"):
        trainer.start()


def test_every_emitted_line_is_a_protocol_v2_message() -> None:
    trainer, lines = make_trainer(FakeBackend(), save_checkpoint=lambda i, note: CheckpointRef("c", "/c"))

    trainer.start()
    trainer.run()

    assert lines.lines
    for line in lines.lines:
        message = decode(line)
        assert message.is_event
    metrics = lines.of_type("metrics")
    inner = [payload["metrics"] for payload in metrics]
    assert [point["iteration"] for point in inner] == [1, 2, 3, 4]
    assert inner[0]["timesteps"] == 208


def test_target_iterations_must_be_reachable() -> None:
    with pytest.raises(TrainerError, match="at least 1"):
        Trainer(FakeBackend(), target_iterations=0)
