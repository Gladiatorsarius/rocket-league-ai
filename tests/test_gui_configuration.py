from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtWidgets import QLabel
from rocket_league_ai.config.io import create_experiment_layout, save_config
from rocket_league_ai.config.models import EnvironmentConfig, ExperimentConfig, TrainingConfig
from rocket_league_ai.config.presets import PresetStore
from rocket_league_ai.gui.pages.configuration import ConfigurationPage, format_value
from rocket_league_ai.gui.services import ExperimentRepository


def visible_texts(widget) -> str:
    return "\n".join(label.text() for label in widget.findChildren(QLabel) if label.isVisible())


def make_experiment(root: Path, name: str, **overrides) -> ExperimentConfig:
    config = ExperimentConfig(name=name, description="Soccar baseline", **overrides)
    create_experiment_layout(root, config)
    return config


@pytest.fixture
def experiments_root(tmp_path: Path) -> Path:
    root = tmp_path / "experiments"
    root.mkdir()
    return root


def test_a_valid_configuration_is_shown_with_its_values(qapp, experiments_root: Path):
    make_experiment(experiments_root, "baseline", environment=EnvironmentConfig(tick_skip=4, team_size=2))
    page = ConfigurationPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "Configuration loaded"
    assert page.experiment_picker.currentText() == "baseline"
    assert page.summary_grid.values["name"].text() == "baseline"
    assert page.summary_grid.values["description"].text() == "Soccar baseline"
    assert page._grids["environment"].values["tick_skip"].text() == "4"
    assert page._grids["environment"].values["team_size"].text() == "2"
    assert page._grids["training"].values["target_iterations"].text() == "1000"
    assert page._grids["training"].values["device"].text() == "cpu"
    assert page._grids["training"].values["seed"].text() == "not set"
    assert page._grids["training"].values["ppo"].text() == "overrides=none"
    assert "no problems" in page.validation_label.text()
    assert page.summary_badge.text() == "Valid"
    assert str(experiments_root / "baseline" / "config.json") in page.path_label.text()
    assert not page.error_banner.isVisible()
    page.close()


def test_configuration_problems_from_the_model_are_listed(qapp, experiments_root: Path):
    make_experiment(experiments_root, "broken", environment=EnvironmentConfig(tick_skip=0))
    page = ConfigurationPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "Configuration problems"
    assert page.summary_badge.text() == "1 problem"
    assert "1 problem" in page.validation_label.text()
    assert "tick_skip must be between 1 and 120" in page.validation_detail.text()
    page.close()


def test_an_unreadable_configuration_is_reported_not_guessed(qapp, experiments_root: Path):
    directory = experiments_root / "half-written"
    directory.mkdir()
    (directory / "config.json").write_text('{"name": "half-written", "training": ', encoding="utf-8")

    page = ConfigurationPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "Configuration error"
    assert page.summary_badge.text() == "Unreadable"
    assert page.error_banner.isVisible()
    assert "cannot parse" in page.error_banner.text()
    assert "cannot parse" in page.validation_detail.text()
    assert page._grids["environment"].values["tick_skip"].text() == "—"
    page.close()


def test_an_experiment_without_a_configuration_file_says_so(qapp, experiments_root: Path):
    (experiments_root / "empty-experiment").mkdir()

    page = ConfigurationPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No configuration file"
    assert page.summary_badge.text() == "Not created yet"
    assert "no config.json yet" in page.validation_label.text()
    page.close()


def test_a_missing_experiments_directory_is_an_honest_empty_state(qapp, tmp_path: Path):
    missing = tmp_path / "does-not-exist"
    page = ConfigurationPage(ExperimentRepository(missing))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No experiments directory"
    assert page.experiment_picker.count() == 0
    assert "does not exist" in page.path_label.text()
    assert page.summary_badge.text() == "Unavailable"
    assert "No experiment available" in visible_texts(page)
    page.close()


def test_an_empty_experiments_directory_is_an_honest_empty_state(qapp, experiments_root: Path):
    page = ConfigurationPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No experiments found"
    assert page.experiment_picker.count() == 0
    assert "No experiment directories" in page.path_label.text()
    page.close()


def test_stored_presets_are_listed_per_kind(qapp, experiments_root: Path):
    store = PresetStore(experiments_root / "presets")
    store.save("training", "fast", TrainingConfig(target_iterations=50, parallel_envs=2))
    store.save("training", "long", TrainingConfig(target_iterations=5000))
    page = ConfigurationPage(ExperimentRepository(experiments_root), PresetStore(experiments_root / "presets"))
    page.show()
    qapp.processEvents()

    assert page.preset_labels["training"].text() == "fast, long"
    assert page.preset_labels["rewards"].text() == "none stored"
    page.close()


def test_the_page_states_that_editing_is_not_implemented(qapp, experiments_root: Path):
    make_experiment(experiments_root, "baseline")
    page = ConfigurationPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert "Editing configuration: not implemented in this milestone" in visible_texts(page)
    assert "not implemented in this milestone" in visible_texts(page)
    page.close()


def test_the_page_fits_the_minimum_window(qapp, experiments_root: Path):
    make_experiment(experiments_root, "baseline")
    page = ConfigurationPage(ExperimentRepository(experiments_root))
    page.resize(1024, 700)
    page.show()
    qapp.processEvents()

    assert page.minimumSizeHint().width() <= page.width()
    content = page.scroll_area.widget()
    assert content.minimumSizeHint().width() <= content.width()
    assert not page.grab().isNull()
    page.close()


def test_a_read_failure_clears_the_previous_configuration(qapp, experiments_root: Path):
    make_experiment(experiments_root, "baseline")
    page = ConfigurationPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()
    assert page._grids["environment"].values["tick_skip"].text() == "8"

    page._show_failure("the experiments directory could not be read")

    assert page.error_banner.isVisible()
    assert page.status_badge.text() == "Could not read experiments"
    assert page._grids["environment"].values["tick_skip"].text() == "—"
    assert page.validation_label.text() == "No configuration loaded."
    page.close()


def test_switching_experiments_loads_the_other_file(qapp, experiments_root: Path):
    make_experiment(experiments_root, "baseline")
    save_config(
        ExperimentConfig(name="second", environment=EnvironmentConfig(team_size=3)),
        experiments_root / "second" / "config.json",
    )
    page = ConfigurationPage(ExperimentRepository(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.experiment_picker.count() == 2
    page.select_experiment("second")
    qapp.processEvents()

    assert page.summary_grid.values["name"].text() == "second"
    assert page._grids["environment"].values["team_size"].text() == "3"
    page.close()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, "Yes"),
        (False, "No"),
        (None, "not set"),
        (1.5, "1.5"),
        (100.0, "100"),
        (7, "7"),
        ((), "none"),
        ({}, "none"),
        (("a", "b"), "a, b"),
        ({"value": 0.5}, "value=0.5"),
        (0.123456789, "0.123456789"),
        (1.0 / 3.0, "0.333333333333"),
    ],
)
def test_configuration_values_are_rendered_as_the_file_states_them(value, expected):
    assert format_value(value) == expected
