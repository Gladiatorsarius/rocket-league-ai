from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtWidgets import QLabel
from rocket_league_ai.config.io import create_experiment_layout, save_config
from rocket_league_ai.config.models import EnvironmentConfig, ExperimentConfig, TrainingConfig
from rocket_league_ai.config.presets import PresetStore
from rocket_league_ai.gui.main import MainWindow
from rocket_league_ai.gui.pages.experiments import ExperimentsPage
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


def test_every_experiment_directory_is_listed_with_what_it_holds(qapp, experiments_root: Path):
    paths = create_experiment_layout(
        experiments_root,
        ExperimentConfig(name="baseline", environment=EnvironmentConfig(tick_skip=8)),
    )
    for published in ("iter_00010", "iter_00020"):
        (paths["checkpoints"] / published).mkdir()
        (paths["checkpoints"] / published / "metadata.json").write_text("{}", encoding="utf-8")
    (paths["checkpoints"] / ".tmp-iter_00030").mkdir()
    (paths["checkpoints"] / ".tmp-iter_00030" / "metadata.json").write_text("{}", encoding="utf-8")
    (paths["checkpoints"] / "not-a-checkpoint").mkdir()
    (paths["logs"] / "train.log").write_text("started\n", encoding="utf-8")

    page = ExperimentsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "1 experiment"
    cells = table_cells(page.table)
    assert len(cells) == 1
    assert cells[0][0] == "baseline"
    assert cells[0][1] == "read"
    assert cells[0][2] == "ok"
    assert cells[0][3] == "2"  # the in-flight .tmp publication is not a published checkpoint
    assert cells[0][4] == "1"
    assert not page.empty_label.isVisible()
    page.close()


def test_refreshing_shows_a_configuration_file_that_appeared(qapp, experiments_root: Path):
    (experiments_root / "empty-experiment").mkdir()
    page = ExperimentsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()
    assert page.detail_grid.values["state"].text() == "config.json is missing"

    save_config(ExperimentConfig(name="empty-experiment"), experiments_root / "empty-experiment" / "config.json")
    page.refresh()
    qapp.processEvents()

    assert page.detail_grid.values["state"].text() == "0 problems"
    assert table_cells(page.table)[0][1] == "read"
    page.close()


def test_a_directory_whose_name_starts_with_presets_is_still_an_experiment(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="presets-baseline"))
    PresetStore(experiments_root / "presets").save("training", "fast", TrainingConfig(target_iterations=10))

    page = ExperimentsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert [row[0] for row in table_cells(page.table)] == ["presets-baseline"]
    page.close()


def test_the_preset_store_beside_the_experiments_is_not_an_experiment(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    PresetStore(experiments_root / "presets").save("training", "fast", TrainingConfig(target_iterations=10))

    page = ExperimentsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert [row[0] for row in table_cells(page.table)] == ["baseline"]
    assert page.status_badge.text() == "1 experiment"
    page.close()


def test_the_selected_experiment_shows_its_configuration_state(qapp, experiments_root: Path):
    paths = create_experiment_layout(
        experiments_root, ExperimentConfig(name="baseline", environment=EnvironmentConfig(tick_skip=0))
    )
    page = ExperimentsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.selected_name == "baseline"
    assert page.detail_grid.values["name"].text() == "baseline"
    assert page.detail_grid.values["config"].text() == str(paths["config"])
    assert page.detail_grid.values["state"].text() == "1 problem"
    assert "tick_skip must be between 1 and 120" in page.detail_grid.values["issues"].text()
    page.close()


def test_an_experiment_with_a_broken_configuration_is_marked_unreadable(qapp, experiments_root: Path):
    directory = experiments_root / "broken"
    directory.mkdir()
    (directory / "config.json").write_text("not json at all", encoding="utf-8")

    page = ExperimentsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    cells = table_cells(page.table)
    assert cells[0][1] == "error"
    assert cells[0][2] == "unreadable"
    assert page.detail_grid.values["state"].text() == "could not be read"
    assert "cannot parse" in page.detail_grid.values["issues"].text()
    page.close()


def test_an_experiment_without_a_configuration_file_is_listed_honestly(qapp, experiments_root: Path):
    (experiments_root / "empty-experiment").mkdir()
    page = ExperimentsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    cells = table_cells(page.table)
    assert cells[0][1] == "missing"
    assert cells[0][2] == "no configuration"
    assert page.detail_grid.values["state"].text() == "config.json is missing"
    page.close()


def test_an_empty_experiments_root_is_an_honest_empty_state(qapp, experiments_root: Path):
    page = ExperimentsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No experiments found"
    assert page.table.rowCount() == 0
    assert page.empty_label.isVisible()
    assert "No experiment directories" in page.empty_label.text()
    assert page.detail_grid.values["name"].text() == "No experiment selected"
    page.close()


def test_a_missing_experiments_root_is_an_honest_empty_state(qapp, tmp_path: Path):
    page = ExperimentsPage(ExperimentRepository(tmp_path / "absent"))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No experiments directory"
    assert page.empty_label.isVisible()
    assert "does not exist" in page.empty_label.text()
    page.close()


def test_the_page_says_creating_experiments_is_not_implemented(qapp, experiments_root: Path):
    page = ExperimentsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    texts = visible_texts(page)
    assert "Creating and starting experiments: not implemented in this milestone" in texts
    page.close()


def test_the_window_opens_the_real_experiments_and_configuration_pages(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    window = MainWindow(experiments_root=experiments_root)
    window.resize(1024, 700)
    window.show()
    qapp.processEvents()

    assert window.experiments_page.isVisible() is False  # the dashboard is shown first
    window.nav_buttons["Experiments"].click()
    qapp.processEvents()
    assert window.current_page_name == "Experiments"
    assert window.experiments_page.isVisible()
    assert "Experiments" not in window.placeholder_pages

    window.nav_buttons["Configuration"].click()
    qapp.processEvents()
    assert window.current_page_name == "Configuration"
    assert window.configuration_page.isVisible()
    assert window.configuration_page.experiment_picker.currentText() == "baseline"

    for page in (window.experiments_page, window.configuration_page):
        assert page.minimumSizeHint().width() <= page.width()
        assert not page.grab().isNull()
    for name, button in window.nav_buttons.items():
        assert button.fontMetrics().horizontalAdvance(name) <= button.width() - 24

    window.close()
    qapp.processEvents()


def test_the_window_survives_a_broken_configuration_file(qapp, experiments_root: Path):
    directory = experiments_root / "broken"
    directory.mkdir()
    (directory / "config.json").write_text("{}", encoding="utf-8")
    save_config(ExperimentConfig(name="fine"), experiments_root / "fine" / "config.json")

    window = MainWindow(experiments_root=experiments_root)
    window.show()
    qapp.processEvents()
    window.nav_buttons["Experiments"].click()
    qapp.processEvents()

    cells = table_cells(window.experiments_page.table)
    assert {row[0] for row in cells} == {"broken", "fine"}
    assert window.isVisible()
    window.close()
    qapp.processEvents()
