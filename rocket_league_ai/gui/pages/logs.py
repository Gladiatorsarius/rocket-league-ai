"""The Logs and Diagnostics page: the log files on disk and the GUI's own environment.

Logs are read from files. Live streaming from a running process is not implemented
in this milestone, and the page says so instead of pretending the view follows a run.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from rocket_league_ai.gui.pages.scaffold import PageScaffold, not_implemented_panel
from rocket_league_ai.gui.services import LogFile, LogService, ServiceError
from rocket_league_ai.gui.widgets.common import DetailGrid, card

_COLUMNS = ("Experiment", "File", "Size", "Last written")
_TAIL_LINES = 400


class LogsPage(PageScaffold):
    def __init__(
        self,
        service: LogService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Logs and Diagnostics",
            "Log files written under the experiments root, and the environment this GUI runs in.",
            parent,
        )
        self.service = service if service is not None else LogService("experiments")
        self.logs: tuple[LogFile, ...] = ()
        self.selected_path: str | None = None
        #: True while the newest file is the one on screen; picking an older file stops the follow.
        self.follows_newest = True

        self.body.addWidget(self._build_logs_card())
        self.body.addWidget(self._build_content_card())
        self.body.addWidget(self._build_diagnostics_card())
        self.body.addWidget(
            not_implemented_panel(
                "Live log streaming",
                "This view reads a log file when the page refreshes. Following a running training "
                "process as it writes is not implemented in this milestone.",
            )
        )
        self.body.addStretch(1)

        self.refresh_requested.connect(self.refresh)
        self.refresh()

    def _build_logs_card(self) -> QWidget:
        frame, layout = card("Log files", "Every *.log file under an experiment's logs directory, newest first.")
        self.table = QTableWidget(0, len(_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(_COLUMNS))
        vertical_header = self.table.verticalHeader()
        if vertical_header is not None:
            vertical_header.setVisible(False)
            vertical_header.setDefaultSectionSize(30)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            for column in (0, 2, 3):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.table)

        self.empty_label = QLabel("")
        self.empty_label.setObjectName("detailCaption")
        self.empty_label.setWordWrap(True)
        self.empty_label.setVisible(False)
        layout.addWidget(self.empty_label)
        return frame

    def _build_content_card(self) -> QWidget:
        frame, layout = card(
            "Log content",
            f"The last {_TAIL_LINES} lines of the selected file. The line count says how much of the file that is.",
        )
        self.content_caption = QLabel("No log file selected.")
        self.content_caption.setObjectName("detailCaption")
        self.content_caption.setWordWrap(True)
        layout.addWidget(self.content_caption)

        self.content_view = QPlainTextEdit()
        self.content_view.setReadOnly(True)
        self.content_view.setObjectName("logView")
        self.content_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.content_view.setMinimumHeight(260)
        fixed_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        fixed_font.setPointSize(9)
        self.content_view.setFont(fixed_font)
        self.content_view.setPlaceholderText("No log content to show.")
        layout.addWidget(self.content_view)
        return frame

    def _build_diagnostics_card(self) -> QWidget:
        frame, layout = card(
            "Diagnostics",
            "What this GUI found installed where it runs. Missing pieces are reported as missing, not worked around.",
        )
        diagnostics = self.service.diagnostics()
        self.diagnostics_grid = DetailGrid(
            {diagnostic.name: diagnostic.name for diagnostic in diagnostics},
            caption_width=150,
        )
        layout.addWidget(self.diagnostics_grid)
        self.diagnostics_grid.set_values(
            {
                diagnostic.name: (
                    diagnostic.version if diagnostic.available else f"not installed (version {diagnostic.version})"
                )
                for diagnostic in diagnostics
            }
        )
        return frame

    def refresh(self) -> None:
        try:
            self.logs = self.service.logs()
        except OSError as exc:
            self.logs = ()
            self.set_status("Could not read logs", "danger")
            self.show_error(str(exc))
            self._fill_table()
            return
        self.clear_error()
        if not self.logs:
            self.set_status("No log files", "warning")
            self.empty_label.setText(
                f"No *.log files found under {self.service.root}. Nothing has written a log there yet."
            )
        else:
            count = len(self.logs)
            self.set_status(f"{count} log file{'s' if count != 1 else ''}", "good")
            self.empty_label.setText("")
        self.empty_label.setVisible(not self.logs)
        self._fill_table()

    def _fill_table(self) -> None:
        self.table.setRowCount(len(self.logs))
        for row, log in enumerate(self.logs):
            values = (
                log.experiment,
                log.display_name,
                _format_size(log.size_bytes),
                log.modified_at.strftime("%Y-%m-%d %H:%M"),
            )
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                if column == 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if column == 1:
                    item.setToolTip(str(log.path))
                self.table.setItem(row, column, item)
        height = 38 + max(1, len(self.logs)) * 30 + 4
        self.table.setFixedHeight(min(height, 260))

        paths = [str(log.path) for log in self.logs]
        if self.logs and (self.follows_newest or self.selected_path not in paths):
            index = 0
        elif self.logs:
            index = paths.index(str(self.selected_path))
        else:
            self.selected_path = None
            self._show_log(None)
            return
        # Selecting the row the table already has emits no selectionChanged, so the
        # content pane is refreshed here instead of relying on the signal.
        self.table.selectRow(index)
        self.selected_path = paths[index]
        self._show_log(self.logs[index])

    def _on_selection_changed(self) -> None:
        model = self.table.selectionModel()
        rows = model.selectedRows() if model is not None else []
        if not rows:
            self.selected_path = None
            self._show_log(None)
            return
        index = rows[0].row()
        if 0 <= index < len(self.logs):
            self.follows_newest = index == 0
            self.selected_path = str(self.logs[index].path)
            self._show_log(self.logs[index])

    def _show_log(self, log: LogFile | None) -> None:
        if log is None:
            self.content_caption.setText("No log file selected.")
            self.content_view.setPlainText("")
            return
        try:
            tail = self.service.tail(log.path, _TAIL_LINES)
        except ServiceError as exc:
            self.content_caption.setText(f"{log.path} could not be read.")
            self.content_view.setPlainText("")
            self.show_error(str(exc))
            return
        self.clear_error()
        if tail.truncated_by_size:
            caption = (
                f"{log.path} · file is {_format_size(tail.size_bytes)}; showing its last "
                f"{_plural(tail.shown_lines, 'line')} read from the last {_format_size(tail.read_bytes)}"
            )
        elif tail.truncated:
            caption = f"{log.path} · showing the last {tail.shown_lines} of {tail.total_lines} lines"
        else:
            caption = f"{log.path} · {_plural(tail.total_lines, 'line')}, all shown"
        self.content_caption.setText(caption)
        self.content_view.setPlainText("\n".join(tail.lines))


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KiB"
    return f"{size_bytes / (1024 * 1024):.1f} MiB"
