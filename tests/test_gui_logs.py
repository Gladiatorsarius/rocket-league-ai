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


def test_refreshing_updates_the_content_pane_of_the_same_file(qapp, experiments_root: Path):
    path = write_log(experiments_root, "baseline", "train.log", "first\n")
    page = LogsPage(LogService(experiments_root))
    page.show()
    qapp.processEvents()
    assert page.content_view.toPlainText() == "first"

    path.write_text("first\nsecond\n", encoding="utf-8")
    page.refresh()
    qapp.processEvents()

    assert page.content_view.toPlainText().splitlines() == ["first", "second"]
    assert "2 lines, all shown" in page.content_caption.text()
    page.close()


def test_refreshing_switches_to_a_newer_log_file(qapp, experiments_root: Path):
    old = write_log(experiments_root, "baseline", "old.log", "old content\n")
    page = LogsPage(LogService(experiments_root))
    page.show()
    qapp.processEvents()
    assert page.content_view.toPlainText() == "old content"

    new = write_log(experiments_root, "baseline", "new.log", "new content\n")
    os.utime(old, (1_700_000_000, 1_700_000_000))
    os.utime(new, (1_800_000_000, 1_800_000_000))
    page.refresh()
    qapp.processEvents()

    # The page was showing the newest file, so it follows the new newest one.
    assert page.selected_path == str(new)
    assert page.content_view.toPlainText() == "new content"
    page.close()


def test_a_newer_file_does_not_steal_the_selection_from_an_older_one(qapp, experiments_root: Path):
    old = write_log(experiments_root, "baseline", "old.log", "old content\n")
    newer = write_log(experiments_root, "baseline", "newer.log", "newer content\n")
    os.utime(old, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_800_000_000, 1_800_000_000))
    page = LogsPage(LogService(experiments_root))
    page.show()
    qapp.processEvents()

    page.table.selectRow(1)  # the older file, chosen by hand
    qapp.processEvents()
    assert page.selected_path == str(old)

    newest = write_log(experiments_root, "baseline", "newest.log", "newest content\n")
    os.utime(newest, (1_900_000_000, 1_900_000_000))
    page.refresh()
    qapp.processEvents()

    assert page.selected_path == str(old)
    assert page.content_view.toPlainText() == "old content"
    assert page.table.rowCount() == 3
    page.close()


def test_a_file_over_the_read_cap_is_described_without_a_fake_line_count(qapp, experiments_root: Path):
    line = "x" * 99 + "\n"
    text = line * 46_000  # about 4.6 MB, over the 4 MiB cap
    write_log(experiments_root, "baseline", "train.log", text)

    page = LogsPage(LogService(experiments_root))
    page.show()
    qapp.processEvents()

    caption = page.content_caption.text()
    assert "file is 4.4 MiB" in caption or "file is 4.5 MiB" in caption or "file is 4.3 MiB" in caption
    assert "read from the last 4.0 MiB" in caption
    assert len(page.content_view.toPlainText().splitlines()) == 400
    page.close()


def test_a_log_outside_the_experiments_root_is_refused(tmp_path: Path):
    root = tmp_path / "experiments"
    root.mkdir()
    outside = tmp_path / "outside.log"
    outside.write_text("secret\n", encoding="utf-8")
    service = LogService(root)

    with pytest.raises(ServiceError):
        service.tail(outside)


def test_a_missing_package_reads_as_not_installed_with_an_unknown_version(qapp, experiments_root: Path):
    service = LogService(experiments_root)
    diagnostics = {item.name: item for item in service.diagnostics()}
    missing = [
        item
        for item in diagnostics.values()
        if not item.available
    ]
    page = LogsPage(service)
    page.show()
    qapp.processEvents()
    values = {name: label.text() for name, label in page.diagnostics_grid.values.items()}

    for item in missing:
        assert values[item.name] == f"not installed (version {item.version})"
        assert "not installed (not installed)" not in values[item.name]
    for name, item in diagnostics.items():
        if item.available:
            assert values[name] == item.version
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
