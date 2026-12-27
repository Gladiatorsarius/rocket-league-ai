from __future__ import annotations

import csv
from pathlib import Path

import pytest
from rocket_league_ai.training.metrics import (
    EVALUATION,
    TRAINING,
    MetricSample,
    MetricsError,
    MetricsLog,
    MetricsRecorder,
)


def test_samples_are_kept_in_iteration_order():
    log = MetricsLog(TRAINING)
    log.append(3, {"reward": 1.0})
    log.append(1, {"reward": 0.5})
    log.append(2, {"reward": 0.75})
    assert [sample.iteration for sample in log.samples] == [1, 2, 3]
    assert log.series("reward") == ((1, 0.5), (2, 0.75), (3, 1.0))


def test_a_repeated_iteration_replaces_its_sample():
    log = MetricsLog(TRAINING)
    log.append(1, {"reward": 0.5})
    log.append(1, {"reward": 0.9})
    assert len(log) == 1
    assert log.series("reward") == ((1, 0.9),)


def test_missing_metrics_stay_unavailable_instead_of_becoming_zero():
    log = MetricsLog(TRAINING)
    log.append(1, {"reward": 1.0})
    log.append(2, {"reward": 2.0, "kl": 0.01})

    assert log.series("kl") == ((2, 0.01),)
    summary = log.summary("kl")
    assert summary.count == 1
    assert summary.mean == pytest.approx(0.01)

    absent = log.summary("entropy")
    assert absent.available is False
    assert absent.count == 0
    assert absent.last is None
    assert absent.mean is None


def test_summary_reports_bounds_and_mean():
    log = MetricsLog(TRAINING)
    for iteration, value in enumerate([1.0, 3.0, 2.0], start=1):
        log.append(iteration, {"reward": value})
    summary = log.summary("reward")
    assert (summary.first, summary.last, summary.minimum, summary.maximum) == (1.0, 2.0, 1.0, 3.0)
    assert summary.mean == pytest.approx(2.0)


def test_names_follow_first_appearance():
    log = MetricsLog(TRAINING)
    log.append(1, {"reward": 1.0, "entropy": 0.5})
    log.append(2, {"kl": 0.1, "reward": 2.0})
    assert log.names() == ("reward", "entropy", "kl")


def test_csv_export_writes_an_empty_cell_for_a_metric_a_row_did_not_record(tmp_path: Path):
    log = MetricsLog(TRAINING)
    log.append(1, {"reward": 1.0})
    log.append(2, {"reward": 2.0, "kl": 0.01})
    path = log.to_csv(tmp_path / "metrics" / "training.csv")

    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["kind", "iteration", "reward", "kl"]
    assert rows[1] == ["training", "1", "1.0", ""]
    assert rows[2] == ["training", "2", "2.0", "0.01"]


def test_csv_export_can_be_limited_to_chosen_columns(tmp_path: Path):
    log = MetricsLog(TRAINING)
    log.append(1, {"reward": 1.0, "kl": 0.5})
    path = log.to_csv(tmp_path / "narrow.csv", columns=("reward",))
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["kind", "iteration", "reward"]
    assert rows[1] == ["training", "1", "1.0"]


def test_training_and_evaluation_logs_stay_separate(tmp_path: Path):
    recorder = MetricsRecorder()
    recorder.log(TRAINING).append(10, {"reward": 1.5})
    recorder.log(EVALUATION).append(1, {"win_rate": 0.5})

    assert recorder.training.kind == TRAINING
    assert recorder.evaluation.kind == EVALUATION
    assert recorder.training.names() == ("reward",)
    assert recorder.evaluation.names() == ("win_rate",)

    training_path, evaluation_path = recorder.to_csv(tmp_path)
    assert training_path.name == "training_metrics.csv"
    assert evaluation_path.name == "evaluation_metrics.csv"
    assert "win_rate" not in training_path.read_text()


def test_unknown_kind_and_negative_iteration_are_refused():
    with pytest.raises(MetricsError, match="unknown metric kind"):
        MetricsLog("validation")
    with pytest.raises(MetricsError, match="unknown metric kind"):
        MetricsRecorder().log("validation")
    with pytest.raises(MetricsError, match="must not be negative"):
        MetricsLog(TRAINING).append(-1, {"reward": 0.0})


def test_sample_values_are_floats():
    sample = MetricsLog(TRAINING).append(1, {"reward": 1})
    assert isinstance(sample, MetricSample)
    assert isinstance(sample.values["reward"], float)



def test_reading_a_large_log_back_does_not_sort_it_once_per_row():
    """Sorting after every append made loading a log quadratic: 30k rows took 10s."""
    import time

    log = MetricsLog(TRAINING)
    started = time.monotonic()
    for iteration in range(30_000):
        log.append(iteration, {"reward": 1.0})
    elapsed = time.monotonic() - started

    assert len(log) == 30_000
    assert elapsed < 2.0, f"30k appends took {elapsed:.1f}s, which is the quadratic path again"


def test_an_out_of_order_sample_is_placed_in_order_and_replaces_a_repeat():
    log = MetricsLog(TRAINING)
    for iteration in (5, 1, 3):
        log.append(iteration, {"reward": float(iteration)})
    log.append(3, {"reward": 99.0})

    assert [sample.iteration for sample in log.samples] == [1, 3, 5]
    assert log.series("reward") == ((1, 1.0), (3, 99.0), (5, 5.0))
