from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtWidgets import QLabel
from rocket_league_ai.config.io import create_experiment_layout
from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.gui.main import MainWindow
from rocket_league_ai.gui.metrics_service import MetricsService
from rocket_league_ai.gui.pages.evaluation import EvaluationPage
from rocket_league_ai.gui.services import ExperimentRepository
from rocket_league_ai.training.metrics import EVALUATION, TRAINING, MetricsRecorder


def visible_texts(widget) -> str:
    return "\n".join(label.text() for label in widget.findChildren(QLabel) if label.isVisible())


def table_cells(table) -> list[list[str]]:
    return [
        [table.item(row, column).text() for column in range(table.columnCount())]
        for row in range(table.rowCount())
    ]


@pytest.fixture
def experiments_root(tmp_path: Path) -> Path:
    root = tmp_path / "experiments"
    root.mkdir()
    return root


def write_metrics(root: Path, training: dict[int, dict[str, float]], evaluation: dict[int, dict[str, float]]) -> None:
    paths = create_experiment_layout(root, ExperimentConfig(name="baseline"))
    recorder = MetricsRecorder()
    for iteration, values in training.items():
        recorder.log(TRAINING).append(iteration, values)
    for iteration, values in evaluation.items():
        recorder.log(EVALUATION).append(iteration, values)
    recorder.to_csv(paths["metrics"])


def test_recorded_evaluation_metrics_are_summarised(qapp, experiments_root: Path):
    write_metrics(
        experiments_root,
        {10: {"reward": 1.0}},
        {10: {"win_rate": 0.25}, 20: {"win_rate": 0.75}},
    )
    page = EvaluationPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "1 evaluation metric"
    cells = table_cells(page.table)
    assert cells == [["win_rate", "2", "0.2500", "0.7500", "0.2500", "0.7500", "0.5000"]]
    assert not page.empty_label.isVisible()
    page.close()


def test_training_metrics_are_not_shown_as_evaluation_results(qapp, experiments_root: Path):
    write_metrics(experiments_root, {10: {"reward": 1.0}}, {})
    page = EvaluationPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No evaluation metrics"
    assert page.table.rowCount() == 0
    assert page.empty_label.isVisible()
    assert "reward" not in page.table.item(0, 0).text() if page.table.rowCount() else True
    page.close()


def test_no_evaluation_record_is_stated_plainly(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    page = EvaluationPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    assert "No evaluation metrics have been recorded" in page.empty_label.text()
    assert "No evaluation has been recorded for this experiment yet" in page.results_label.text()
    assert page.results_table.rowCount() == 0, "a win rate appears only after a run measured one"
    assert page.progress_label.text() == (
        "This experiment has no published checkpoint yet, so there is nothing to evaluate."
    )
    assert not page.start_button.isEnabled()
    assert not page.cancel_button.isEnabled()
    page.close()


def test_a_broken_evaluation_log_is_reported(qapp, experiments_root: Path):
    paths = create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    (paths["metrics"] / "evaluation_metrics.csv").write_text(
        "kind,iteration,win_rate\nevaluation,10,high\n", encoding="utf-8"
    )
    page = EvaluationPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "Metric log error"
    assert page.error_banner.isVisible()
    assert "win_rate is not a number" in page.error_banner.text()
    page.close()


def test_no_experiment_is_an_honest_state(qapp, tmp_path: Path):
    page = EvaluationPage(ExperimentRepository(tmp_path / "absent"), MetricsService(tmp_path / "absent"))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No experiment"
    assert page.selector.combo.count() == 0
    assert page.table.rowCount() == 0
    page.close()


def test_the_window_opens_the_real_evaluation_page(qapp, experiments_root: Path):
    write_metrics(experiments_root, {}, {10: {"win_rate": 0.5}})
    window = MainWindow(experiments_root=experiments_root)
    window.resize(1024, 700)
    window.show()
    qapp.processEvents()

    window.nav_buttons["Evaluation"].click()
    qapp.processEvents()

    assert window.current_page_name == "Evaluation"
    assert window.evaluation_page.isVisible()
    assert "Evaluation" not in window.placeholder_pages
    assert window.evaluation_page.table.rowCount() == 1
    assert window.evaluation_page.minimumSizeHint().width() <= window.evaluation_page.width()
    assert not window.evaluation_page.grab().isNull()
    window.close()
    qapp.processEvents()


def test_closing_the_window_stops_an_evaluation_process(
    qapp, experiments_root: Path, monkeypatch
) -> None:
    """A run left behind would keep a simulation nobody can see or stop."""
    from rocket_league_ai.gui.main import MainWindow

    closed: list[str] = []

    window = MainWindow(experiments_root=experiments_root)
    monkeypatch.setattr(
        window.evaluation_page.evaluation_service,
        "close",
        lambda: closed.append("closed"),
    )

    window.close()
    qapp.processEvents()

    assert closed == ["closed"]


def test_a_checkpoint_that_cannot_load_is_not_called_missing(qapp, experiments_root: Path) -> None:
    """A checkpoint on disk that does not validate is a different problem from none at all."""
    from rocket_league_ai.config.io import create_experiment_layout
    from rocket_league_ai.config.models import ExperimentConfig

    paths = create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    broken = paths["checkpoints"] / "ckpt-0001"
    broken.mkdir(parents=True)
    (broken / "metadata.json").write_text("{}", encoding="utf-8")

    page = EvaluationPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()

    assert "1 checkpoint on disk" in page.progress_label.text()
    assert "none of them can be loaded" in page.progress_label.text()
    assert not page.start_button.isEnabled()
    page.close()


def test_the_episode_count_lives_in_the_label_not_on_the_bar() -> None:
    from rocket_league_ai.gui.evaluation_service import EvaluationProgress
    from rocket_league_ai.gui.pages.evaluation import EvaluationPage

    text = EvaluationPage._progress_text(
        EvaluationProgress(
            state="cancelling",
            checkpoint="ckpt-0001",
            completed=8,
            total=400,
            message="cancelling: the run stops at the end of the episode it is playing",
        )
    )

    assert "8 of 400 episodes played" in text


def test_the_page_marks_and_clears_the_best_result(qapp, experiments_root: Path) -> None:
    """The mark is the person's choice: the page records it and shows which row has it."""
    from rocket_league_ai.evaluation.results import (
        EvaluationResult,
        EvaluationSettings,
        EvaluationSummary,
        ResultStore,
    )

    paths = create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    store = ResultStore(paths["root"] / "evaluations")
    older = store.save(
        EvaluationResult(
            checkpoint="ckpt-0001",
            experiment="baseline",
            settings=EvaluationSettings(episodes=2),
            summary=EvaluationSummary(episodes=2, returns=(1.0, 1.0), lengths=(3, 3)),
            created_at="2026-12-27T10:00:00+00:00",
        )
    )
    newer = store.save(
        EvaluationResult(
            checkpoint="ckpt-0002",
            experiment="baseline",
            settings=EvaluationSettings(episodes=2),
            summary=EvaluationSummary(episodes=2, returns=(2.0, 2.0), lengths=(3, 3)),
            created_at="2026-12-27T11:00:00+00:00",
        )
    )

    page = EvaluationPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()
    page.selector.combo.setCurrentText("baseline")
    qapp.processEvents()

    assert page.results_table.rowCount() == 2
    assert not page.clear_best_button.isEnabled(), "nothing is marked yet"

    # the newest result is the first row
    page.results_table.selectRow(0)
    page._on_mark_best()
    qapp.processEvents()

    assert page.results_table.item(0, 1).text() == "best"
    assert page.results_table.item(1, 1).text() == ""
    assert store.best() == newer
    assert page.clear_best_button.isEnabled()

    page._on_clear_best()
    qapp.processEvents()

    assert store.best() is None
    assert page.results_table.item(0, 1).text() == ""
    assert older.is_file() and newer.is_file(), "clearing the mark keeps both results"
    assert len(store.paths()) == 2
    page.close()


def test_a_recorded_result_shows_its_moment_and_the_full_checkpoint_name(
    qapp, experiments_root: Path
) -> None:
    """A checkpoint folder is a long timestamp, so the column holds one, and the moment reads."""
    from rocket_league_ai.evaluation.results import (
        EvaluationResult,
        EvaluationSettings,
        EvaluationSummary,
        ResultStore,
    )

    paths = create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    store = ResultStore(paths["root"] / "evaluations")
    store.save(
        EvaluationResult(
            checkpoint="2026-12-27_18-40-12",
            experiment="baseline",
            settings=EvaluationSettings(episodes=2),
            summary=EvaluationSummary(episodes=2, returns=(1.0, 1.0), lengths=(3, 3)),
            created_at="2026-12-27T18:40:12.123456+00:00",
        )
    )

    page = EvaluationPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.resize(1180, 900)
    page.show()
    qapp.processEvents()
    page.selector.combo.setCurrentText("baseline")
    qapp.processEvents()

    assert page.results_table.item(0, 0).text() == "2026-12-27_18-40-12"
    assert page.results_table.columnWidth(0) >= 170, "a timestamped name needs room"
    assert page.results_table.item(0, 11).text() == "2026-12-27 18:40"
    assert page.results_table.horizontalHeaderItem(11).text() == "Recorded (UTC)"
    # whether the whole row fits at a given window width is a rendering property: the
    # screenshot is what checks it, and this test checks the values are there to fit.
    page.close()


def test_the_page_offers_an_opponent_and_records_it(qapp, experiments_root: Path) -> None:
    """A run can be played against another published checkpoint, and the row says which."""
    from rocket_league_ai.evaluation.results import (
        EvaluationResult,
        EvaluationSettings,
        EvaluationSummary,
        ResultStore,
    )

    paths = create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    store = ResultStore(paths["root"] / "evaluations")
    store.save(
        EvaluationResult(
            checkpoint="ckpt-0001",
            experiment="baseline",
            settings=EvaluationSettings(episodes=2, opponent="ckpt-0002"),
            summary=EvaluationSummary(
                episodes=2, returns=(1.0, 1.0), lengths=(3, 3), goals_for=1, goals_against=1
            ),
            created_at="2026-12-27T10:00:00+00:00",
        )
    )

    page = EvaluationPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()
    page.selector.combo.setCurrentText("baseline")
    qapp.processEvents()

    assert page.opponent_combo.itemText(0) == "none", "playing alone is the default"
    assert page._chosen_opponent() is None
    # where the combo's checkpoints come from is another test's business
    page.opponent_combo.addItem("ckpt-0001")
    page.opponent_combo.setCurrentText("ckpt-0001")
    assert page._chosen_opponent() == "ckpt-0001"

    assert page.results_table.rowCount() == 1
    assert page.results_table.item(0, 2).text() == "ckpt-0002", "the row names the opponent"
    page.close()


def test_several_checkpoints_can_be_queued_and_cleared(qapp, experiments_root: Path) -> None:
    """A comparison queues its checkpoints, then runs them one after another."""
    from rocket_league_ai.config.io import create_experiment_layout
    from rocket_league_ai.config.models import ExperimentConfig
    from rocket_league_ai.gui.evaluation_service import QueuedRun

    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))

    page = EvaluationPage(ExperimentRepository(experiments_root), MetricsService(experiments_root))
    page.show()
    qapp.processEvents()
    page.selector.combo.setCurrentText("baseline")
    qapp.processEvents()

    # the queue is what is under test here, not where the checkpoints come from
    page.pending = [
        QueuedRun(checkpoint="ckpt-0001", episodes=2),
        QueuedRun(checkpoint="ckpt-0002", episodes=2, seed=7),
    ]
    page._show_queue()

    assert page.queue_table.rowCount() == 2
    assert "2 queued" in page.queue_label.text()
    assert page.queue_table.item(0, 1).text() == "none", "no opponent unless one is chosen"
    assert page.queue_table.item(0, 4).text() == "waiting (not started)"
    assert page.queue_table.item(1, 3).text() == "7"
    assert page.start_queue_button.isEnabled()

    page._on_clear_queue()

    assert page.queue_table.rowCount() == 0
    assert page.queue_label.text() == "Nothing is queued."
    assert not page.start_queue_button.isEnabled()
    page.close()
