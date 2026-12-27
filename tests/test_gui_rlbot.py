"""The Play vs AI / RLBot page: the checks a match needs, said plainly."""

from __future__ import annotations

from pathlib import Path

from rocket_league_ai.config.io import create_experiment_layout
from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.gui.pages.rlbot import BOT_CONFIG_NAME, LOOKS_CONFIG_NAME, RLBotPage
from rocket_league_ai.gui.services import ExperimentRepository


def page_for(root: Path) -> RLBotPage:
    page = RLBotPage(ExperimentRepository(root))
    page.show()
    return page


def table_cells(table) -> list[list[str]]:
    return [
        [table.item(row, column).text() for column in range(table.columnCount())]
        for row in range(table.rowCount())
    ]


def test_the_page_says_which_checks_it_ran(qapp, tmp_path: Path) -> None:
    root = tmp_path / "experiments"
    create_experiment_layout(root, ExperimentConfig(name="demo"))

    page = page_for(root)
    qapp.processEvents()
    page.selector.combo.setCurrentText("demo")
    qapp.processEvents()

    cells = table_cells(page.table)
    names = [row[0] for row in cells]
    assert "rlbot" in names
    assert page.status_label.text().startswith("RLBot")
    page.close()


def test_an_experiment_without_a_checkpoint_says_what_is_missing(qapp, tmp_path: Path) -> None:
    root = tmp_path / "experiments"
    create_experiment_layout(root, ExperimentConfig(name="demo"))

    page = page_for(root)
    qapp.processEvents()
    page.selector.combo.setCurrentText("demo")
    qapp.processEvents()

    checkpoint = next(row for row in table_cells(page.table) if row[0] == "checkpoint")
    assert checkpoint[1] == "failed"
    assert "checkpoint" in checkpoint[2].lower()
    # a failed check says what to do; a check that passed says nothing
    assert checkpoint[3]
    passed = [row for row in table_cells(page.table) if row[1] == "ok"]
    assert all(row[3] == "" for row in passed)
    assert page.status_badge.text().endswith("failed")
    page.close()


def test_the_page_shows_the_config_files_the_project_ships(qapp, tmp_path: Path) -> None:
    page = page_for(tmp_path / "experiments")

    bot_config = page.config_texts[BOT_CONFIG_NAME]
    looks = page.config_texts[LOOKS_CONFIG_NAME]
    assert bot_config.isReadOnly() and looks.isReadOnly(), "the page shows them, it does not own them"
    assert "[Locations]" in bot_config.toPlainText()
    assert "python_file" in bot_config.toPlainText()
    assert "rlbot_bot.py" in bot_config.toPlainText()
    assert "looks_config = looks.toml" in bot_config.toPlainText()
    assert "[Bot Loadout]" in looks.toPlainText()
    assert page.config_paths[BOT_CONFIG_NAME].text().endswith("bot/rlbot.toml")
    page.close()


def test_a_missing_config_file_is_reported_not_blank(qapp, tmp_path: Path, monkeypatch) -> None:
    import rocket_league_ai.gui.pages.rlbot as page_module

    monkeypatch.setattr(page_module, "PROJECT_ROOT", tmp_path)
    page = page_for(tmp_path / "experiments")

    assert "is missing from this project" in page.config_texts[BOT_CONFIG_NAME].toPlainText()
    page.close()


def test_the_page_does_not_offer_to_start_a_match(qapp, tmp_path: Path) -> None:
    page = page_for(tmp_path / "experiments")

    assert "cannot start a match" in page.note_label.text()
    page.close()
