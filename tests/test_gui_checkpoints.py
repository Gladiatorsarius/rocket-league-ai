from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PyQt6.QtWidgets import QLabel
from rocket_league_ai.config.io import create_experiment_layout
from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.gui.checkpoint_service import CheckpointService
from rocket_league_ai.gui.main import MainWindow
from rocket_league_ai.gui.pages.checkpoints import CheckpointsPage
from rocket_league_ai.gui.services import ExperimentRepository
from rocket_league_ai.training.checkpoints import (
    LATEST_FILE,
    METADATA_FILE,
    STATE_FILE,
    Architecture,
    CheckpointManager,
    new_metadata,
)

ARCH = Architecture(
    actor="standins:build_actor",
    critic="standins:build_critic",
    obs_dim=92,
    action_dim=90,
    action_space="discrete",
)


def visible_texts(widget) -> str:
    return "\n".join(label.text() for label in widget.findChildren(QLabel) if label.isVisible())


def table_cells(table) -> list[list[str]]:
    return [
        [table.item(row, column).text() for column in range(table.columnCount())]
        for row in range(table.rowCount())
    ]


def weights(value: float) -> dict[str, object]:
    return {"actor.weight": torch.full((2, 3), value), "iteration": torch.tensor(1)}


@pytest.fixture
def experiments_root(tmp_path: Path) -> Path:
    root = tmp_path / "experiments"
    root.mkdir()
    return root


def publish(root: Path, experiment: str, checkpoint_id: str, iteration: int, best: bool = False) -> CheckpointManager:
    paths = create_experiment_layout(root, ExperimentConfig(name=experiment))
    manager = CheckpointManager(paths["checkpoints"])
    metadata = new_metadata(checkpoint_id, experiment, iteration, iteration * 1024, ARCH, is_best=best)
    manager.publish(metadata, state=weights(float(iteration)), snapshot=weights(float(iteration)))
    return manager


def test_published_checkpoints_are_listed_newest_first(qapp, experiments_root: Path):
    manager = publish(experiments_root, "baseline", "baseline-iter-00050", 50)
    manager.publish(
        new_metadata("baseline-iter-00100", "baseline", 100, 102_400, ARCH),
        state=weights(2.0),
        snapshot=weights(2.0),
    )
    page = CheckpointsPage(ExperimentRepository(experiments_root), CheckpointService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "2 checkpoints"
    cells = table_cells(page.table)
    assert [row[0] for row in cells] == ["baseline-iter-00100", "baseline-iter-00050"]
    assert cells[0][1] == "100"
    assert cells[0][2] == "102,400"
    assert cells[0][4] == "resumable"
    assert cells[0][5] == "valid"
    assert page.latest_grid.values["id"].text() == "baseline-iter-00100"
    assert page.latest_grid.values["iteration"].text() == "100"
    assert "obs 92" in page.latest_grid.values["architecture"].text()
    assert not page.empty_label.isVisible()
    page.close()


def test_an_in_flight_temporary_directory_is_never_listed(qapp, experiments_root: Path):
    manager = publish(experiments_root, "baseline", "baseline-iter-00050", 50)
    temporary = manager.root / ".tmp-baseline-iter-00100"
    temporary.mkdir()
    (temporary / METADATA_FILE).write_text("{}", encoding="utf-8")
    page = CheckpointsPage(ExperimentRepository(experiments_root), CheckpointService(experiments_root))
    page.show()
    qapp.processEvents()

    assert [row[0] for row in table_cells(page.table)] == ["baseline-iter-00050"]
    page.close()


def test_a_checkpoint_that_does_not_validate_is_marked_not_hidden(qapp, experiments_root: Path):
    manager = publish(experiments_root, "baseline", "baseline-iter-00050", 50)
    (manager.path("baseline-iter-00050") / STATE_FILE).unlink()
    page = CheckpointsPage(ExperimentRepository(experiments_root), CheckpointService(experiments_root))
    page.show()
    qapp.processEvents()

    cells = table_cells(page.table)
    assert cells[0][0] == "baseline-iter-00050"
    assert cells[0][5] == "invalid"
    assert page.status_badge.text() == "1 checkpoint invalid"
    assert "state.pt" in page.table.item(0, 5).toolTip()
    page.close()


def test_a_latest_file_naming_a_missing_checkpoint_is_reported(qapp, experiments_root: Path):
    manager = publish(experiments_root, "baseline", "baseline-iter-00050", 50)
    (manager.root / LATEST_FILE).write_text("baseline-iter-99999\n", encoding="utf-8")
    page = CheckpointsPage(ExperimentRepository(experiments_root), CheckpointService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.latest_grid.values["id"].text() == "baseline-iter-99999"
    assert "not published here" in page.latest_grid.values["state"].text()
    page.close()


def test_a_latest_naming_a_published_but_invalid_checkpoint_keeps_its_metadata(qapp, experiments_root: Path):
    manager = publish(experiments_root, "baseline", "baseline-iter-00010", 10)
    manager.publish(
        new_metadata("baseline-iter-00020", "baseline", 20, 20_480, ARCH),
        state=weights(2.0),
        snapshot=weights(2.0),
    )
    (manager.path("baseline-iter-00020") / STATE_FILE).unlink()

    page = CheckpointsPage(ExperimentRepository(experiments_root), CheckpointService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.latest_grid.values["id"].text() == "baseline-iter-00020"
    assert page.latest_grid.values["iteration"].text() == "20"
    assert page.latest_grid.values["steps"].text() == "20,480"
    assert "published but does not validate" in page.latest_grid.values["state"].text()
    assert "state.pt" in page.latest_grid.values["state"].text()
    assert "not published here" not in page.latest_grid.values["state"].text()
    cells = table_cells(page.table)
    assert cells[0][0] == "baseline-iter-00020"
    assert cells[0][1] == "20"
    assert cells[0][5] == "invalid"
    page.close()


def test_an_unreadable_latest_file_reads_differently_from_a_missing_one(qapp, experiments_root: Path):
    manager = publish(experiments_root, "baseline", "baseline-iter-00010", 10)
    (manager.root / LATEST_FILE).chmod(0o000)
    try:
        page = CheckpointsPage(ExperimentRepository(experiments_root), CheckpointService(experiments_root))
        page.show()
        qapp.processEvents()

        assert page.error_banner.isVisible()
        assert page.latest_grid.values["state"].text() == "the LATEST file could not be read"
        assert page.latest_grid.values["id"].text() != "No LATEST file"
        page.close()
    finally:
        (manager.root / LATEST_FILE).chmod(0o600)


def test_the_latest_card_shows_the_checkpoint_size(qapp, experiments_root: Path):
    publish(experiments_root, "baseline", "baseline-iter-00010", 10)
    page = CheckpointsPage(ExperimentRepository(experiments_root), CheckpointService(experiments_root))
    page.show()
    qapp.processEvents()

    size = page.latest_grid.values["size"].text()
    assert size.endswith(("B", "KiB", "MiB"))
    assert size != "Unavailable"
    page.close()


def test_an_experiment_without_checkpoints_is_an_honest_empty_state(qapp, experiments_root: Path):
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    page = CheckpointsPage(ExperimentRepository(experiments_root), CheckpointService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No checkpoints"
    assert page.table.rowCount() == 0
    assert page.empty_label.isVisible()
    assert "No published checkpoint" in page.empty_label.text()
    assert page.latest_grid.values["id"].text() == "No LATEST file"
    assert page.latest_grid.values["state"].text() == "nothing published yet"
    page.close()


def test_broken_metadata_is_reported_as_invalid(qapp, experiments_root: Path):
    manager = publish(experiments_root, "baseline", "baseline-iter-00050", 50)
    (manager.path("baseline-iter-00050") / METADATA_FILE).write_text(json.dumps({"id": "other"}), encoding="utf-8")
    page = CheckpointsPage(ExperimentRepository(experiments_root), CheckpointService(experiments_root))
    page.show()
    qapp.processEvents()

    cells = table_cells(page.table)
    assert cells[0][5] == "invalid"
    assert page.status_badge.text() == "1 checkpoint invalid"
    page.close()


def test_the_page_says_publishing_is_not_implemented(qapp, experiments_root: Path):
    page = CheckpointsPage(ExperimentRepository(experiments_root), CheckpointService(experiments_root))
    page.show()
    qapp.processEvents()

    assert "Publishing, pruning and reloading: not implemented in this milestone" in visible_texts(page)
    page.close()


def test_the_window_opens_the_real_checkpoints_page(qapp, experiments_root: Path):
    publish(experiments_root, "baseline", "baseline-iter-00050", 50)
    window = MainWindow(experiments_root=experiments_root)
    window.resize(1024, 700)
    window.show()
    qapp.processEvents()

    window.nav_buttons["Checkpoints"].click()
    qapp.processEvents()

    assert window.current_page_name == "Checkpoints"
    assert window.checkpoints_page.isVisible()
    assert "Checkpoints" not in window.placeholder_pages
    assert window.checkpoints_page.table.rowCount() == 1
    assert window.checkpoints_page.minimumSizeHint().width() <= window.checkpoints_page.width()
    assert not window.checkpoints_page.grab().isNull()
    window.close()
    qapp.processEvents()
