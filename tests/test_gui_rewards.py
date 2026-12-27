from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtWidgets import QLabel
from rocket_league_ai.config.io import create_experiment_layout
from rocket_league_ai.config.models import ExperimentConfig, RewardComponentConfig, RewardConfig
from rocket_league_ai.gui.main import MainWindow
from rocket_league_ai.gui.pages.rewards import RewardsPage, _weight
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


def make_experiment(root: Path, name: str, rewards: RewardConfig) -> None:
    create_experiment_layout(root, ExperimentConfig(name=name, rewards=rewards))


def test_registered_components_are_listed_with_their_parameters(qapp, experiments_root: Path):
    make_experiment(experiments_root, "baseline", RewardConfig(search_paths=(FIXTURES,)))
    page = RewardsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "2 components"
    cells = table_cells(page.table)
    assert [row[0] for row in cells] == ["constant", "zero"]
    assert {row[1] for row in cells} == {"test"}
    assert cells[0][2] == "1"
    assert cells[0][3] == "value"
    assert cells[0][4] == "constant stand-in reward"
    assert not page.empty_label.isVisible()
    page.close()


def test_both_weight_columns_use_the_same_formatting():
    assert _weight(1.0) == "1"
    assert _weight(0.123456789) == "0.123456789"
    assert _weight(2.5) == "2.5"


def test_configured_components_are_cross_checked_against_the_registry(qapp, experiments_root: Path):
    make_experiment(
        experiments_root,
        "baseline",
        RewardConfig(
            components=(
                RewardComponentConfig(name="constant", weight=2.5),
                RewardComponentConfig(name="goal", weight=1.0),
                RewardComponentConfig(name="zero", weight=1.0, enabled=False),
            ),
            search_paths=(FIXTURES,),
        ),
    )
    page = RewardsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert table_cells(page.configured_table) == [
        ["constant", "2.5", "Yes", "yes"],
        ["goal", "1", "Yes", "no"],
        ["zero", "1", "No", "yes"],
    ]
    assert page.warning_label.isVisible()
    assert "Configured but not registered: goal" in page.warning_label.text()
    page.close()


def test_all_components_disabled_is_a_warning(qapp, experiments_root: Path):
    make_experiment(
        experiments_root,
        "baseline",
        RewardConfig(
            components=(RewardComponentConfig(name="constant", weight=1.0, enabled=False),),
            search_paths=(FIXTURES,),
        ),
    )
    page = RewardsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.warning_label.isVisible()
    assert "Every configured component is disabled" in page.warning_label.text()
    assert "Configured but not registered" not in page.warning_label.text()
    page.close()


def test_no_configured_components_says_training_would_refuse(qapp, experiments_root: Path):
    make_experiment(experiments_root, "baseline", RewardConfig(search_paths=(FIXTURES,)))
    page = RewardsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.configured_table.rowCount() == 0
    assert page.configured_empty_label.isVisible()
    assert "Training refuses to start" in page.configured_empty_label.text()
    assert not page.warning_label.isVisible()
    page.close()


def test_an_empty_registry_is_reported_as_empty(qapp, experiments_root: Path, tmp_path: Path):
    empty = tmp_path / "no_rewards"
    empty.mkdir()
    make_experiment(experiments_root, "baseline", RewardConfig(search_paths=(str(empty),)))
    page = RewardsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "Nothing registered"
    assert page.table.rowCount() == 0
    assert page.empty_label.isVisible()
    assert "An empty registry is a valid state" in page.empty_label.text()
    page.close()


def test_no_search_paths_is_an_honest_empty_state(qapp, experiments_root: Path):
    # An experiment can still name no search paths, even though the default now
    # points at the package's own rewards directory.
    make_experiment(experiments_root, "baseline", RewardConfig(search_paths=()))
    page = RewardsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No search paths"
    assert "nothing was looked for" in page.empty_label.text()
    page.close()


def test_an_unimportable_reward_module_is_a_discovery_error(qapp, experiments_root: Path, tmp_path: Path):
    broken = tmp_path / "broken_rewards"
    broken.mkdir()
    (broken / "broken.py").write_text("import this_module_does_not_exist\n", encoding="utf-8")
    make_experiment(experiments_root, "baseline", RewardConfig(search_paths=(str(broken),)))
    page = RewardsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "Discovery error"
    assert page.error_banner.isVisible()
    assert "cannot import broken.py" in page.error_banner.text()
    page.close()


def test_a_discovery_failure_is_not_reported_as_not_registered(qapp, experiments_root: Path, tmp_path: Path):
    broken = tmp_path / "broken_rewards"
    broken.mkdir()
    (broken / "broken.py").write_text("import this_module_does_not_exist\n", encoding="utf-8")
    make_experiment(
        experiments_root,
        "baseline",
        RewardConfig(
            components=(RewardComponentConfig(name="constant", weight=1.0),),
            search_paths=(str(broken),),
        ),
    )
    page = RewardsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert table_cells(page.configured_table) == [["constant", "1", "Yes", "unknown (discovery failed)"]]
    assert not page.warning_label.isVisible()
    assert "Discovery failed" in page.empty_label.text()
    assert "empty registry is a valid state" not in page.empty_label.text()
    page.close()


def test_an_unreadable_configuration_does_not_claim_there_are_no_components(qapp, experiments_root: Path):
    directory = experiments_root / "broken"
    directory.mkdir()
    (directory / "config.json").write_text("{not json", encoding="utf-8")
    page = RewardsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert "could not be read" in page.configured_empty_label.text()
    assert "configures no reward components" not in page.configured_empty_label.text()
    assert not page.warning_label.isVisible()
    page.close()


def test_the_page_says_editing_weights_is_not_implemented(qapp, experiments_root: Path):
    page = RewardsPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    texts = visible_texts(page)
    assert "Editing weights and measuring contributions: not implemented in this milestone" in texts
    page.close()


def test_the_window_opens_the_real_rewards_page(qapp, experiments_root: Path):
    make_experiment(
        experiments_root,
        "baseline",
        RewardConfig(
            components=(RewardComponentConfig(name="constant", weight=1.0),),
            search_paths=(FIXTURES,),
        ),
    )
    window = MainWindow(experiments_root=experiments_root)
    window.resize(1024, 700)
    window.show()
    qapp.processEvents()

    window.nav_buttons["Rewards"].click()
    qapp.processEvents()

    assert window.current_page_name == "Rewards"
    assert window.rewards_page.isVisible()
    assert "Rewards" not in window.placeholder_pages
    assert window.rewards_page.table.rowCount() == 2
    assert window.rewards_page.configured_table.rowCount() == 1
    assert window.rewards_page.minimumSizeHint().width() <= window.rewards_page.width()
    assert not window.rewards_page.grab().isNull()
    window.close()
    qapp.processEvents()
