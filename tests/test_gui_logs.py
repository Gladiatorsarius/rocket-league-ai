from __future__ import annotations

import os
import platform
from pathlib import Path

import pytest
from PyQt6.QtWidgets import QLabel
from rocket_league_ai.config.io import create_experiment_layout
from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.gui.main import MainWindow
from rocket_league_ai.gui.pages.logs import LogsPage
from rocket_league_ai.gui.services import LogService, ServiceError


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


def write_log(root: Path, experiment: str, name: str, text: str) -> Path:
    paths = create_experiment_layout(root, ExperimentConfig(name=experiment))
    path = paths["logs"] / name
    path.write_text(text, encoding="utf-8")
    return path


def test_log_files_are_listed_newest_first(qapp, experiments_root: Path):
    older = write_log(experiments_root, "baseline", "older.log", "one\n")
    newer = write_log(experiments_root, "baseline", "newer.log", "two\n")
    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_800_000_000, 1_800_000_000))

    page = LogsPage(LogService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "2 log files"
    cells = table_cells(page.table)
    assert [row[1] for row in cells] == ["newer.log", "older.log"]
    assert cells[0][0] == "baseline"
    assert cells[0][2] == "4 B"
    assert not page.empty_label.isVisible()
    page.close()


def test_a_short_log_is_shown_completely_and_labelled_that_way(qapp, experiments_root: Path):
    write_log(experiments_root, "baseline", "train.log", "\n".join(f"line {index}" for index in range(5)))

    page = LogsPage(LogService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.content_view.toPlainText().splitlines()[-1] == "line 4"
    assert "5 lines, all shown" in page.content_caption.text()
    page.close()


def test_a_log_longer_than_the_view_is_truncated_and_labelled(qapp, experiments_root: Path):
    write_log(experiments_root, "baseline", "train.log", "\n".join(f"line {index}" for index in range(600)))

    page = LogsPage(LogService(experiments_root))
    page.show()
    qapp.processEvents()

    lines = page.content_view.toPlainText().splitlines()
    assert len(lines) == 400
    assert lines[0] == "line 200"
    assert lines[-1] == "line 599"
    assert "showing the last 400 of 600 lines" in page.content_caption.text()
    page.close()


def test_an_unreadable_log_file_is_reported(qapp, experiments_root: Path):
    path = write_log(experiments_root, "baseline", "train.log", "started\n")
    path.chmod(0o000)
    try:
        page = LogsPage(LogService(experiments_root))
        page.show()
        qapp.processEvents()

        assert page.error_banner.isVisible()
        assert "cannot read" in page.error_banner.text()
        assert page.content_view.toPlainText() == ""
        assert "could not be read" in page.content_caption.text()
        page.close()
    finally:
        path.chmod(0o600)


def test_no_log_files_is_an_honest_empty_state(qapp, experiments_root: Path):
    page = LogsPage(LogService(experiments_root))
    page.show()
    qapp.processEvents()

    assert page.status_badge.text() == "No log files"
    assert page.table.rowCount() == 0
    assert page.empty_label.isVisible()
    assert "No *.log files found" in page.empty_label.text()
    assert page.content_caption.text() == "No log file selected."
    page.close()


def test_diagnostics_report_the_real_environment(qapp, experiments_root: Path):
    page = LogsPage(LogService(experiments_root))
    page.show()
    qapp.processEvents()

    values = {name: label.text() for name, label in page.diagnostics_grid.values.items()}
    assert values["Python"] == platform.python_version()
    assert "PyQt6" in values
    assert values["torch"] != "not installed"
    assert all(value for value in values.values())
    page.close()


def test_the_page_says_live_streaming_is_not_implemented(qapp, experiments_root: Path):
    page = LogsPage(LogService(experiments_root))
    page.show()
    qapp.processEvents()

    assert "Live log streaming: not implemented in this milestone" in visible_texts(page)
    page.close()


def test_the_window_opens_the_real_logs_page(qapp, experiments_root: Path):
    write_log(experiments_root, "baseline", "train.log", "episode 1\n")
    window = MainWindow(experiments_root=experiments_root)
    window.resize(1024, 700)
    window.show()
    qapp.processEvents()

    window.nav_buttons["Logs and Diagnostics"].click()
    qapp.processEvents()

    assert window.current_page_name == "Logs and Diagnostics"
    assert window.logs_page.isVisible()
    assert "Logs and Diagnostics" not in window.placeholder_pages
    assert window.logs_page.table.rowCount() == 1
    assert window.logs_page.minimumSizeHint().width() <= window.logs_page.width()
    assert not window.logs_page.grab().isNull()
    window.close()
    qapp.processEvents()


def test_the_service_refuses_a_missing_file(tmp_path: Path):
    service = LogService(tmp_path)
    with pytest.raises(ServiceError):
        service.tail(tmp_path / "absent.log")
