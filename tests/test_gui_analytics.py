from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PyQt6.QtWidgets import QLabel
from rocket_league_ai.config.io import create_experiment_layout
from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.gui.main import MainWindow
from rocket_league_ai.gui.metrics_service import MetricsService
from rocket_league_ai.gui.pages.analytics import AnalyticsPage
from rocket_league_ai.gui.services import ExperimentRepository
from rocket_league_ai.training.metrics import EVALUATION, TRAINING, MetricsRecorder


def visible_texts(widget) -> str:
    return "\n".join(label.text() for label in widget.findChildren(QLabel) if label.isVisible())


@pytest.fixture
def experiments_root(tmp_path: Path) -> Path:
    root = tmp_path / "experiments"
    root.mkdir()
    return root


def write_metrics(
    root: Path,
    experiment: str,
    training: dict[int, dict[str, float]],
    evaluation: dict[int, dict[str, float]] | None = None,
) -> Path:
    paths = create_experiment_layout(root, ExperimentConfig(name=experiment))
    recorder = MetricsRecorder()
    for iteration, values in training.items():
        recorder.log(TRAINING).append(iteration, values)
    for iteration, values in (evaluation or {}).items():
        recorder.log(EVALUATION).append(iteration, values)
    recorder.to_csv(paths["metrics"])
    return paths["metrics"]


def test_recorded_training_metrics_are_charted_with_a_summary(qapp, experiments_root: Path):
    write_metrics(
        experiments_root,
        "baseline",
        {10: {"reward": 1.0}, 20: {"reward": 2.0}, 30: {"reward": 4.0}},
        {30: {"win_rate": 0.5}},
    )
    page = AnalyticsPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "4 recorded iterations"
    assert page.metric_picker.currentText() == "reward"
    assert page.chart.points == [(10, 1.0), (20, 2.0), (30, 4.0)]
    values = {name: label.text() for name, label in page.summary_grid.values.items()}
    assert values["points"] == "3"
    assert values["first"] == "1.0000"
    assert values["last"] == "4.0000"
    assert values["min"] == "1.0000"
    assert values["max"] == "4.0000"
    assert values["mean"] == "2.3333"
    assert "iterations 10 to 30" in page.series_label.text()
    assert "win_rate" in page.names_label.text()
    assert not page.error_banner.isVisible()
    page.close()


def test_evaluation_metrics_are_kept_apart_from_training_metrics(qapp, experiments_root: Path):
    write_metrics(
        experiments_root,
        "baseline",
        {10: {"reward": 1.0}},
        {10: {"win_rate": 0.25}, 20: {"win_rate": 0.5}},
    )
    page = AnalyticsPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()
    assert page.metric_picker.currentText() == "reward"

    page.kind_picker.setCurrentIndex(1)  # evaluation
    qapp.processEvents()

    assert page.metric_picker.currentText() == "win_rate"
    assert page.chart.points == [(10, 0.25), (20, 0.5)]
    assert "Training: reward" in page.names_label.text()
    assert "Evaluation: win_rate" in page.names_label.text()
    page.close()


def test_a_missing_metric_log_is_an_honest_empty_state(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    page = AnalyticsPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No metrics recorded"
    assert "Nothing has recorded a metric there yet" in page.files_label.text()
    assert page.chart.points == []
    assert {label.text() for label in page.summary_grid.values.values()} == {"Unavailable"}
    assert "No metric recorded in this log." in page.series_label.text()
    page.close()


def test_a_metric_that_was_never_recorded_reads_unavailable(qapp, experiments_root: Path):
    write_metrics(experiments_root, "baseline", {10: {"reward": 1.0}, 20: {"loss": 0.5}})
    page = AnalyticsPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    page.metric_picker.setCurrentText("loss")
    qapp.processEvents()

    assert page.chart.points == [(20, 0.5)]
    values = {name: label.text() for name, label in page.summary_grid.values.items()}
    assert values["points"] == "1"
    assert values["mean"] == "0.5000"
    page.close()


def test_a_broken_metric_log_is_reported_with_the_line(qapp, experiments_root: Path):
    paths = create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    (paths["metrics"] / "training_metrics.csv").write_text(
        "kind,iteration,reward\ntraining,10,1.0\ntraining,not-a-number,2.0\n", encoding="utf-8"
    )
    page = AnalyticsPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "Metric log error"
    assert page.error_banner.isVisible()
    assert "iteration is not a whole number" in page.error_banner.text()
    assert page.chart.points == [(10, 1.0)]
    page.close()


def test_a_non_numeric_value_is_reported_not_dropped(qapp, experiments_root: Path):
    paths = create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    with (paths["metrics"] / "training_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kind", "iteration", "reward"])
        writer.writerow(["training", "10", "nan-ish"])
    page = AnalyticsPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.error_banner.isVisible()
    assert "reward is not a number" in page.error_banner.text()
    page.close()


def test_a_broken_training_log_does_not_hide_a_good_evaluation_log(qapp, experiments_root: Path):
    paths = create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    (paths["metrics"] / "training_metrics.csv").write_text(
        "kind,iteration,reward\ntraining,oops,1.0\n", encoding="utf-8"
    )
    recorder = MetricsRecorder()
    recorder.log(EVALUATION).append(10, {"win_rate": 0.5})
    recorder.log(EVALUATION).to_csv(paths["metrics"] / "evaluation_metrics.csv")

    page = AnalyticsPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.error_banner.isVisible()
    assert "iteration is not a whole number" in page.error_banner.text()
    assert "Training: could not be read" in page.names_label.text()
    assert "Evaluation: win_rate" in page.names_label.text()

    page.kind_picker.setCurrentIndex(1)
    qapp.processEvents()
    assert page.metric_picker.currentText() == "win_rate"
    assert page.chart.points == [(10, 0.5)]
    page.close()


def test_a_tiny_value_is_not_rounded_away(qapp, experiments_root: Path):
    write_metrics(experiments_root, "baseline", {10: {"reward": 1e-6}})
    page = AnalyticsPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    values = {name: label.text() for name, label in page.summary_grid.values.items()}
    assert values["mean"] == "1.000e-06"
    assert values["mean"] != "0.0000"
    page.close()


def test_the_page_says_live_metrics_are_not_implemented(qapp, experiments_root: Path):
    page = AnalyticsPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    assert "Live metric streaming: not implemented in this milestone" in visible_texts(page)
    page.close()


def test_the_window_opens_the_real_analytics_page(qapp, experiments_root: Path):
    write_metrics(experiments_root, "baseline", {10: {"reward": 1.0}, 20: {"reward": 3.0}})
    window = MainWindow(experiments_root=experiments_root)
    window.resize(1024, 700)
    window.show()
    qapp.processEvents()

    window.nav_buttons["Analytics"].click()
    qapp.processEvents()

    assert window.current_page_name == "Analytics"
    assert window.analytics_page.isVisible()
    assert "Analytics" not in window.placeholder_pages
    assert window.analytics_page.chart.points == [(10, 1.0), (20, 3.0)]
    assert window.analytics_page.minimumSizeHint().width() <= window.analytics_page.width()
    assert not window.analytics_page.grab().isNull()
    window.close()
    qapp.processEvents()
