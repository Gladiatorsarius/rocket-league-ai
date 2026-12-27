from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtWidgets import QLabel
from rocket_league_ai.config.io import create_experiment_layout
from rocket_league_ai.config.models import ExperimentConfig, NetworkConfig
from rocket_league_ai.gui.main import MainWindow
from rocket_league_ai.gui.pages.models import ModelsPage
from rocket_league_ai.gui.services import ExperimentRepository

FIXTURES = str(Path("tests/fixtures").resolve())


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


def test_discovered_networks_are_listed(qapp, experiments_root: Path):
    create_experiment_layout(
        experiments_root,
        ExperimentConfig(name="baseline", networks=NetworkConfig(search_paths=(FIXTURES,))),
    )
    page = ModelsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "2 networks"
    cells = table_cells(page.table)
    assert [row[0] for row in cells] == ["actor", "critic"]
    assert [row[1] for row in cells] == ["standins:build_actor", "standins:build_critic"]
    assert {row[2] for row in cells} == {"standins"}
    assert all(row[3] == "test stand-in, not a real architecture" for row in cells)
    assert not page.empty_label.isVisible()
    page.close()


def test_no_search_paths_is_an_honest_empty_state(qapp, experiments_root: Path):
    # The default now points at the package's own ai directory, so this test
    # states the empty case explicitly rather than relying on the default.
    create_experiment_layout(
        experiments_root,
        ExperimentConfig(name="baseline", networks=NetworkConfig(search_paths=())),
    )
    page = ModelsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No search paths"
    assert page.table.rowCount() == 0
    assert page.empty_label.isVisible()
    assert "nothing was looked for" in page.empty_label.text()
    assert "Search paths: none configured" in page.search_paths_label.text()
    page.close()


def test_an_empty_registry_is_reported_as_empty_not_invented(qapp, experiments_root: Path, tmp_path: Path):
    empty = tmp_path / "no_networks"
    empty.mkdir()
    create_experiment_layout(
        experiments_root,
        ExperimentConfig(name="baseline", networks=NetworkConfig(search_paths=(str(empty),))),
    )
    page = ModelsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "Nothing registered"
    assert page.table.rowCount() == 0
    assert "An empty registry is a valid state" in page.empty_label.text()
    page.close()


def test_an_unimportable_module_is_a_discovery_error(qapp, experiments_root: Path, tmp_path: Path):
    broken = tmp_path / "broken_networks"
    broken.mkdir()
    (broken / "broken.py").write_text("import this_module_does_not_exist\n", encoding="utf-8")
    create_experiment_layout(
        experiments_root,
        ExperimentConfig(name="baseline", networks=NetworkConfig(search_paths=(str(broken),))),
    )
    page = ModelsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "Discovery error"
    assert page.error_banner.isVisible()
    assert "cannot import broken.py" in page.error_banner.text()
    assert page.table.rowCount() == 0
    assert "Discovery failed" in page.empty_label.text()
    assert "empty registry is a valid state" not in page.empty_label.text()
    page.close()


def test_compatibility_is_reported_as_not_checked(qapp, experiments_root: Path):
    create_experiment_layout(
        experiments_root,
        ExperimentConfig(name="baseline", networks=NetworkConfig(search_paths=(FIXTURES,))),
    )
    page = ModelsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    text = page.compatibility_label.text()
    assert "Not checked here" in text
    assert "does not build a network" in text
    page.close()


def test_the_page_says_building_networks_is_not_implemented(qapp, experiments_root: Path):
    page = ModelsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert "Building and editing networks: not implemented in this milestone" in visible_texts(page)
    page.close()


def test_a_missing_experiments_root_is_an_honest_state(qapp, tmp_path: Path):
    page = ModelsPage(ExperimentRepository(tmp_path / "absent"))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No experiment"
    assert page.selector.combo.count() == 0
    assert page.table.rowCount() == 0
    page.close()


def test_the_window_opens_the_real_models_page(qapp, experiments_root: Path):
    create_experiment_layout(
        experiments_root,
        ExperimentConfig(name="baseline", networks=NetworkConfig(search_paths=(FIXTURES,))),
    )
    window = MainWindow(experiments_root=experiments_root)
    window.resize(1024, 700)
    window.show()
    qapp.processEvents()

    window.nav_buttons["Models / Networks"].click()
    qapp.processEvents()

    assert window.current_page_name == "Models / Networks"
    assert window.models_page.isVisible()
    assert "Models / Networks" not in window.placeholder_pages
    assert window.models_page.table.rowCount() == 2
    assert window.models_page.minimumSizeHint().width() <= window.models_page.width()
    assert not window.models_page.grab().isNull()
    window.close()
    qapp.processEvents()
