"""The Experiments page: the experiment directories on disk and what each one holds.

Reading the directory is all this milestone does. Creating, deleting or starting an
experiment is not implemented, and the page says so rather than offering buttons
that would do nothing.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from rocket_league_ai.gui.pages.scaffold import PageScaffold, not_implemented_panel
from rocket_league_ai.gui.services import ExperimentEntry, ExperimentRepository
from rocket_league_ai.gui.widgets.common import DetailGrid, card

_COLUMNS = ("Experiment", "Configuration", "Validation", "Checkpoints", "Logs", "Last activity")


class ExperimentsPage(PageScaffold):
    def __init__(
        self,
        repository: ExperimentRepository | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Experiments",
            "Experiment directories under the experiments root, read from disk.",
            parent,
        )
        self.repository = repository if repository is not None else ExperimentRepository("experiments")
        self.entries: tuple[ExperimentEntry, ...] = ()
        self.selected_name: str | None = None

        self.body.addWidget(self._build_root_card())
        self.body.addWidget(self._build_table_card())
        self.body.addWidget(self._build_detail_card())
        self.body.addWidget(
            not_implemented_panel(
                "Creating and starting experiments",
                "This page reads the experiments that exist. Creating a new experiment, starting a "
                "run and deleting one are not implemented in this milestone.",
            )
        )
        self.body.addStretch(1)

        self.refresh_requested.connect(self.refresh)
        self.refresh()

    def _build_root_card(self) -> QWidget:
        frame, layout = card("Experiments root", "Where experiment directories are looked for.")
        self.root_label = QLabel(str(self.repository.root))
        self.root_label.setObjectName("detailValue")
        self.root_label.setWordWrap(True)
        self.root_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.root_label)
        return frame

    def _build_table_card(self) -> QWidget:
        frame, layout = card("Experiments", "One row per directory. Values are read from each directory.")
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
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            for column in range(1, len(_COLUMNS)):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.table)

        self.empty_label = QLabel("")
        self.empty_label.setObjectName("detailCaption")
        self.empty_label.setWordWrap(True)
        self.empty_label.setVisible(False)
        layout.addWidget(self.empty_label)
        return frame

    def _build_detail_card(self) -> QWidget:
        frame, layout = card("Selected experiment", "The configuration file this experiment runs with.")
        self.detail_grid = DetailGrid(
            {
                "name": "Experiment",
                "directory": "Directory",
                "config": "Configuration file",
                "state": "Configuration state",
                "issues": "Problems",
            },
            caption_width=140,
        )
        layout.addWidget(self.detail_grid)
        return frame

    def refresh(self) -> None:
        try:
            self.entries = self.repository.entries()
        except OSError as exc:
            self.entries = ()
            self.set_status("Could not read experiments", "danger")
            self.show_error(str(exc))
            self._fill_table()
            return
        self.clear_error()
        if not self.repository.exists:
            self.set_status("No experiments directory", "warning")
            self.empty_label.setText(
                f"{self.repository.root} does not exist. Nothing has been created there yet."
            )
        elif not self.entries:
            self.set_status("No experiments found", "warning")
            self.empty_label.setText(f"No experiment directories under {self.repository.root}.")
        else:
            count = len(self.entries)
            self.set_status(f"{count} experiment{'s' if count != 1 else ''}", "good")
            self.empty_label.setText("")
        self.empty_label.setVisible(not self.entries)
        self._fill_table()

    def _fill_table(self) -> None:
        self.table.setRowCount(len(self.entries))
        for row, entry in enumerate(self.entries):
            values = (
                entry.name,
                "read" if entry.config is not None else ("error" if entry.error else "missing"),
                _validation_text(entry),
                str(entry.checkpoint_count),
                str(entry.log_count),
                entry.last_activity.strftime("%Y-%m-%d %H:%M") if entry.last_activity else "—",
            )
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                if column >= 3:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if column == 1 and entry.error:
                    item.setToolTip(entry.error)
                self.table.setItem(row, column, item)
        height = 38 + max(1, len(self.entries)) * 30 + 4
        self.table.setFixedHeight(min(height, 320))

        names = [entry.name for entry in self.entries]
        if self.selected_name in names:
            index = names.index(self.selected_name)
        elif self.entries:
            index = 0
        else:
            self.selected_name = None
            self._show_entry(None)
            return
        # Selecting the row the table already has emits no selectionChanged, so the
        # detail pane is refreshed here instead of relying on the signal.
        self.table.selectRow(index)
        self.selected_name = names[index]
        self._show_entry(self.entries[index])

    def _on_selection_changed(self) -> None:
        model = self.table.selectionModel()
        rows = model.selectedRows() if model is not None else []
        if not rows:
            self.selected_name = None
            self._show_entry(None)
            return
        index = rows[0].row()
        if 0 <= index < len(self.entries):
            self.selected_name = self.entries[index].name
            self._show_entry(self.entries[index])

    def _show_entry(self, entry: ExperimentEntry | None) -> None:
        if entry is None:
            self.detail_grid.set_values(
                {
                    "name": "No experiment selected",
                    "directory": "—",
                    "config": "—",
                    "state": "—",
                    "issues": "—",
                }
            )
            return
        if entry.error is not None:
            state = "could not be read"
            issues = entry.error
        elif entry.config is None:
            state = "config.json is missing"
            issues = "a run writes this file when it creates the experiment layout"
        else:
            issue_list = entry.config.issues()
            state = f"{len(issue_list)} problem{'s' if len(issue_list) != 1 else ''}"
            issues = "\n".join(f"· {issue}" for issue in issue_list) if issue_list else "none"
        self.detail_grid.set_values(
            {
                "name": entry.name,
                "directory": str(entry.root),
                "config": str(entry.config_path),
                "state": state,
                "issues": issues,
            }
        )


def _validation_text(entry: ExperimentEntry) -> str:
    if entry.error is not None:
        return "unreadable"
    if entry.config is None:
        return "no configuration"
    count = entry.issue_count
    return "ok" if count == 0 else f"{count} problem{'s' if count != 1 else ''}"
