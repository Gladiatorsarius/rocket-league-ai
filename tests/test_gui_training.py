from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtWidgets import QLabel
from rocket_league_ai.config.io import create_experiment_layout
from rocket_league_ai.config.models import EvaluationConfig, ExperimentConfig, PPOConfig, TrainingConfig
from rocket_league_ai.dashboard.fake_data import FakeDashboardSource, build_fake_snapshot
from rocket_league_ai.dashboard.models import SourceNotReady
from rocket_league_ai.gui.main import MainWindow
from rocket_league_ai.gui.pages.training import TrainingPage
from rocket_league_ai.gui.services import ExperimentRepository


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


class NotReadySource:
    live_updates = True
    supported_commands = frozenset({"start", "stop"})

    def snapshot(self):
        raise SourceNotReady("no snapshot yet")


class BrokenSource:
    live_updates = False
    supported_commands = frozenset()

    def snapshot(self):
        raise RuntimeError("worker pipe closed")


def test_the_plan_comes_from_the_configuration_file(qapp, experiments_root: Path):
    create_experiment_layout(
        experiments_root,
        ExperimentConfig(
            name="baseline",
            training=TrainingConfig(
                target_iterations=2500,
                parallel_envs=4,
                device="cuda",
                seed=7,
                ppo=PPOConfig(overrides={"clip_range": 0.2}),  # a name the learner accepts
            ),
            evaluation=EvaluationConfig(episodes=12),
        ),
    )
    page = TrainingPage(ExperimentRepository(experiments_root), FakeDashboardSource())
    page.show()
    qapp.processEvents()

    values = {name: label.text() for name, label in page.plan_grid.values.items()}
    assert values["target"] == "2,500"
    assert values["environments"] == "4"
    assert values["device"] == "cuda"
    assert values["seed"] == "7"
    assert "clip_range=0.2" in values["ppo"], "the experiment's own value is shown"
    assert values["episodes"] == "12"
    assert "kickoff" in values["packs"], "the page names the packs the run mixes"
    assert "no problems" in page.plan_badge.text()
    page.close()


def test_an_unreadable_configuration_shows_the_parse_error(qapp, experiments_root: Path):
    directory = experiments_root / "broken"
    directory.mkdir()
    (directory / "config.json").write_text("{not json", encoding="utf-8")
    page = TrainingPage(ExperimentRepository(experiments_root), FakeDashboardSource())
    page.show()
    qapp.processEvents()

    assert "could not be read" in page.plan_badge.text()
    assert "cannot parse" in page.plan_badge.text()
    assert "has no configuration file" not in page.plan_badge.text()
    assert page.error_banner.isVisible()
    assert {label.text() for label in page.plan_grid.values.values()} == {"Unavailable"}
    page.close()


def test_a_missing_configuration_file_reads_differently_from_a_broken_one(qapp, experiments_root: Path):
    (experiments_root / "empty-experiment").mkdir()
    page = TrainingPage(ExperimentRepository(experiments_root), FakeDashboardSource())
    page.show()
    qapp.processEvents()

    assert "does not exist yet" in page.plan_badge.text()
    assert not page.error_banner.isVisible()
    page.close()


def test_the_live_card_says_it_is_a_snapshot(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    page = TrainingPage(ExperimentRepository(experiments_root), FakeDashboardSource())
    page.show()
    qapp.processEvents()

    assert "does not poll" in visible_texts(page)
    page.close()


def test_live_numbers_are_reported_not_estimated(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    page = TrainingPage(ExperimentRepository(experiments_root), FakeDashboardSource())
    page.show()
    qapp.processEvents()

    snapshot = build_fake_snapshot()
    values = {name: label.text() for name, label in page.live_grid.values.items()}
    assert values["status"] == "Running"
    assert values["iteration"] == f"{snapshot.ppo_iteration:,} of {snapshot.target_iterations:,}"
    assert values["steps"] == f"{snapshot.total_environment_steps:,}"
    assert values["throughput"] == f"{snapshot.steps_per_second:,.1f}"
    assert "demo data" in page.live_label.text()
    assert page.status_badge.text() == "Running"
    page.close()


def test_a_worker_that_has_not_reported_yet_is_not_an_error(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    page = TrainingPage(ExperimentRepository(experiments_root), NotReadySource())
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "Waiting for the worker"
    assert "has not reported yet" in page.live_label.text()
    assert {label.text() for label in page.live_grid.values.values()} == {"Unavailable"}
    assert not page.error_banner.isVisible()
    page.close()


def test_a_broken_source_is_surfaced(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    page = TrainingPage(ExperimentRepository(experiments_root), BrokenSource())
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "Training source error"
    assert page.error_banner.isVisible()
    assert "worker pipe closed" in page.error_banner.text()
    page.close()


def test_without_a_source_the_page_says_so(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    page = TrainingPage(ExperimentRepository(experiments_root), None)
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No training source"
    assert "without a training source" in page.live_label.text()
    page.close()


def test_the_protocol_table_says_which_commands_are_executed(qapp, experiments_root: Path):
    page = TrainingPage(ExperimentRepository(experiments_root), FakeDashboardSource())
    page.show()
    qapp.processEvents()

    cells = table_cells(page.protocol_table)
    states = {row[0]: row[2] for row in cells}
    assert states["start_training"] == "executed by the supervisor"
    assert states["start_evaluation"] == "executed by the supervisor"
    assert states["cancel_evaluation"] == "executed by the supervisor"
    assert states["set_observer_speed"] == "declared, not executed"
    assert states["reload_checkpoint"] == "declared, not executed"
    page.close()


def test_the_window_opens_the_real_training_page(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    window = MainWindow(data_source=FakeDashboardSource(), experiments_root=experiments_root)
    window.resize(1024, 700)
    window.show()
    qapp.processEvents()

    window.nav_buttons["Training"].click()
    qapp.processEvents()

    assert window.current_page_name == "Training"
    assert window.training_page.isVisible()
    assert "Training" not in window.placeholder_pages
    assert window.training_page.minimumSizeHint().width() <= window.training_page.width()
    assert not window.training_page.grab().isNull()
    window.close()
    qapp.processEvents()


def test_the_plan_shows_the_iteration_size_and_the_checkpoint_cadence(
    qapp, experiments_root: Path
) -> None:
    """Both numbers decide what a run costs and what it leaves behind, so the plan shows them."""
    from rocket_league_ai.config.io import save_config
    from rocket_league_ai.config.models import CheckpointConfig, ExperimentConfig, TrainingConfig

    config = ExperimentConfig(
        name="demo",
        training=TrainingConfig(target_iterations=500, timesteps_per_iteration=2500),
        checkpoints=CheckpointConfig(every_iterations=25, keep_latest=4),
    )
    save_config(config, experiments_root / "demo" / "config.json")

    page = TrainingPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()
    page.selector.combo.setCurrentText("demo")
    qapp.processEvents()

    assert page.plan_grid.values["timesteps"].text() == "2,500"
    assert page.plan_grid.values["checkpoints"].text() == (
        "every 25 iterations, keeping the latest 4 and the best"
    )
    page.close()


def test_zero_kept_checkpoints_is_not_described_as_keeping_everything() -> None:
    """prune(0) keeps only the best, so the page must not say the others are safe."""
    from rocket_league_ai.config.models import CheckpointConfig
    from rocket_league_ai.gui.pages.training import _checkpoint_cadence

    assert _checkpoint_cadence(CheckpointConfig(every_iterations=50, keep_latest=0)) == (
        "every 50 iterations, keeping only the best checkpoint"
    )
