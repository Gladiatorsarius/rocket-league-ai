"""The page's handle on an evaluation process: progress, cancel, stored results."""

from __future__ import annotations

import sys
import time

import pytest
from rocket_league_ai.evaluation.results import (
    EvaluationResult,
    EvaluationSettings,
    EvaluationSummary,
    ResultStore,
)
from rocket_league_ai.gui.evaluation_service import (
    EvaluationProgress,
    EvaluationService,
    EvaluationServiceError,
)


def script(body: str) -> list[str]:
    return [sys.executable, "-u", "-c", body]


def wait_for(service: EvaluationService, state: str, timeout: float = 10.0) -> EvaluationProgress:
    return wait_until(service, lambda progress: progress.state == state, state, timeout)


def wait_until(
    service: EvaluationService, reached, what: str, timeout: float = 10.0
) -> EvaluationProgress:
    deadline = time.monotonic() + timeout
    progress = service.poll()
    while time.monotonic() < deadline:
        progress = service.poll()
        if reached(progress):
            return progress
        time.sleep(0.02)
    raise AssertionError(f"never reached {what}; last was {progress}")


def test_progress_that_arrives_in_a_batch_is_rendered_as_the_latest_one() -> None:
    service = EvaluationService()
    service.start(
        "config.json",
        "ckpt-0001",
        experiment_root="experiments/demo",
        arguments=script(
            "import json\n"
            "for done in (1, 2, 3):\n"
            "    print(json.dumps({'type': 'evaluation_progress', 'checkpoint': 'ckpt-0001',"
            " 'episodes_done': done, 'episodes_total': 3, 'average_return': 0.5 * done}), flush=True)\n"
            "print(json.dumps({'type': 'evaluation_finished', 'checkpoint': 'ckpt-0001',"
            " 'result': {'metrics': {'episodes': 3, 'average_return': 1.5, 'win_rate': 0.66}}}),"
            " flush=True)\n"
        ),
    )
    try:
        finished = wait_for(service, "finished")
    finally:
        service.close()

    assert finished.completed == 3
    assert finished.total == 3
    assert finished.average_return == 1.5
    assert finished.win_rate == pytest.approx(0.66)
    assert finished.fraction == 1.0


def test_a_cancel_is_shown_until_the_process_says_it_stopped() -> None:
    service = EvaluationService()
    service.start(
        "config.json",
        "ckpt-0001",
        experiment_root="experiments/demo",
        arguments=script(
            "import json, sys\n"
            "print(json.dumps({'type': 'evaluation_progress', 'episodes_done': 1,"
            " 'episodes_total': 50}), flush=True)\n"
            "sys.stdin.readline()\n"
            "print(json.dumps({'type': 'evaluation_cancelled',"
            " 'message': 'cancelled after 1 of 50 episodes'}), flush=True)\n"
        ),
    )
    try:
        first = wait_until(service, lambda progress: progress.completed == 1, "the first episode")
        assert first.completed == 1
        cancelling = service.cancel()
        assert cancelling.state == "cancelling"
        assert service.progress().state == "cancelling", "the request is not the state"

        cancelled = wait_for(service, "cancelled")
    finally:
        service.close()

    assert "cancelled after 1 of 50 episodes" in cancelled.message
    assert not cancelled.active


def test_a_process_that_dies_without_a_result_is_reported_as_failed() -> None:
    service = EvaluationService()
    service.start(
        "config.json",
        "ckpt-0001",
        experiment_root="experiments/demo",
        arguments=script("import sys; sys.exit(3)\n"),
    )
    try:
        failed = wait_for(service, "failed")
    finally:
        service.close()

    assert "exit code 3" in failed.message


def test_only_one_evaluation_runs_at_a_time() -> None:
    service = EvaluationService()
    service.start(
        "config.json",
        "ckpt-0001",
        experiment_root="experiments/demo",
        arguments=script("import time; time.sleep(5)\n"),
    )
    try:
        with pytest.raises(EvaluationServiceError, match="already running"):
            service.start(
                "config.json",
                "ckpt-0002",
                experiment_root="experiments/demo",
                arguments=script("pass\n"),
            )
    finally:
        service.close()


def test_a_checkpoint_must_be_chosen() -> None:
    service = EvaluationService()

    with pytest.raises(EvaluationServiceError, match="select a checkpoint"):
        service.start("config.json", "   ", experiment_root="experiments/demo")


def test_recorded_results_are_listed_newest_first(tmp_path) -> None:
    store = ResultStore(tmp_path / "evaluations")
    moments = (("ckpt-0001", "2026-12-27T10:00:00+00:00"), ("ckpt-0002", "2026-12-27T11:00:00+00:00"))
    for checkpoint, created_at in moments:
        store.save(
            EvaluationResult(
                checkpoint=checkpoint,
                experiment="demo",
                settings=EvaluationSettings(episodes=2),
                summary=EvaluationSummary(episodes=2, returns=(1.0, 1.0), lengths=(3, 3)),
                created_at=created_at,
            )
        )

    service = EvaluationService()

    found = service.results(tmp_path)

    assert [result.checkpoint for result in found] == ["ckpt-0002", "ckpt-0001"]
    assert service.results(tmp_path / "missing") == ()
