"""The Checkpoints page: the published checkpoints of an experiment, validated before shown.

Publication is atomic, so this page reads only complete directories, never a
``.tmp-`` one, and it reports a checkpoint that does not validate instead of
listing it as usable.
"""

from __future__ import annotations

from datetime import datetime

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QWidget

from rocket_league_ai.gui.checkpoint_service import CheckpointService, CheckpointView
from rocket_league_ai.gui.pages.scaffold import ExperimentSelector, PageScaffold, not_implemented_panel
from rocket_league_ai.gui.services import ExperimentRepository
from rocket_league_ai.gui.widgets.common import DetailGrid, card
from rocket_league_ai.training.checkpoints import CheckpointMetadata

_COLUMNS = ("Checkpoint", "Iteration", "Env steps", "Created", "Flags", "State")


class CheckpointsPage(PageScaffold):
    def __init__(
        self,
        repository: ExperimentRepository | None = None,
        service: CheckpointService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Checkpoints",
            "Published checkpoints of the selected experiment, validated through the checkpoint manager.",
            parent,
        )
        self.repository = repository if repository is not None else ExperimentRepository("experiments")
        self.service = service if service is not None else CheckpointService(self.repository.root)
        self.view = CheckpointView(root=self.repository.root)

        self.selector_card, selector_layout = card(
            "Experiment",
            "Checkpoints are read from the experiment's checkpoints directory.",
        )
        self.selector = ExperimentSelector(self.repository)
        self.selector.selection_changed.connect(lambda name: self.refresh())
        selector_layout.addWidget(self.selector)
        self.path_label = QLabel("")
        self.path_label.setObjectName("detailCaption")
        self.path_label.setWordWrap(True)
        selector_layout.addWidget(self.path_label)

        self.body.addWidget(self.selector_card)
        self.body.addWidget(self._build_latest_card())
        self.body.addWidget(self._build_table_card())
        self.body.addWidget(
            not_implemented_panel(
                "Publishing, pruning and reloading",
                "This page reads what is published. Saving a checkpoint on demand, pruning old ones and "
                "reloading one into a run are protocol v2 commands that no process executes yet.",
            )
        )
        self.body.addStretch(1)

        self.refresh_requested.connect(self.refresh)
        self.refresh()

    def _build_latest_card(self) -> QWidget:
        frame, layout = card("Latest checkpoint", "The id in the LATEST file, and what its metadata says.")
        self.latest_grid = DetailGrid(
            {
                "id": "Checkpoint",
                "iteration": "Iteration",
                "steps": "Environment steps",
                "architecture": "Architecture",
                "created": "Created",
                "size": "Size",
                "state": "State",
            },
            caption_width=140,
        )
        layout.addWidget(self.latest_grid)
        return frame

    def _build_table_card(self) -> QWidget:
        frame, layout = card("Published checkpoints", "Newest first. A checkpoint that does not validate is marked.")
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
            # The id is the column a reader needs in full, so it sizes to its content
            # and the last column takes the slack instead.
            header.setMinimumSectionSize(56)
            for column in range(len(_COLUMNS) - 1):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(len(_COLUMNS) - 1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)

        self.empty_label = QLabel("")
        self.empty_label.setObjectName("detailCaption")
        self.empty_label.setWordWrap(True)
        self.empty_label.setVisible(False)
        layout.addWidget(self.empty_label)
        return frame

    def refresh(self) -> None:
        self.clear_error()
        self.selector.refresh()
        entry = self.selector.current_entry
        if entry is None:
            self.view = CheckpointView(root=self.repository.root)
            self.path_label.setText("No experiment selected.")
            self.set_status("No experiment", "warning")
            self._apply()
            return
        self.view = self.service.load(entry.name)
        self.path_label.setText(str(self.view.root))
        if self.view.error is not None:
            self.set_status("Checkpoint error", "danger")
            self.show_error(self.view.error)
        elif not self.view.rows:
            self.set_status("No checkpoints", "warning")
        else:
            invalid = sum(1 for row in self.view.rows if not row.valid)
            if invalid:
                self.set_status(f"{invalid} checkpoint{'s' if invalid != 1 else ''} invalid", "danger")
            else:
                count = len(self.view.rows)
                self.set_status(f"{count} checkpoint{'s' if count != 1 else ''}", "good")
        self._apply()

    def _apply(self) -> None:
        rows = self.view.rows
        latest = next((row for row in rows if row.id == self.view.latest_id), None)
        if self.view.latest_id is None:
            unreadable = self.view.error is not None
            self.latest_grid.set_values(
                {
                    "id": "Unavailable" if unreadable else "No LATEST file",
                    "iteration": "Unavailable",
                    "steps": "Unavailable",
                    "architecture": "Unavailable",
                    "created": "Unavailable",
                    "size": "Unavailable",
                    "state": (
                        "the LATEST file could not be read" if unreadable else "nothing published yet"
                    ),
                }
            )
        elif latest is None:
            self.latest_grid.set_values(
                {
                    "id": self.view.latest_id,
                    "iteration": "Unavailable",
                    "steps": "Unavailable",
                    "architecture": "Unavailable",
                    "created": "Unavailable",
                    "size": "Unavailable",
                    "state": "LATEST names a checkpoint that is not published here",
                }
            )
        elif latest.metadata is None:
            self.latest_grid.set_values(
                {
                    "id": latest.id,
                    "iteration": "Unavailable",
                    "steps": "Unavailable",
                    "architecture": "Unavailable",
                    "created": "Unavailable",
                    "size": _format_size(latest.size_bytes),
                    "state": f"published but not readable: {latest.problem or 'unknown problem'}",
                }
            )
        else:
            metadata = latest.metadata
            problem = latest.problem
            state = "valid" if problem is None else f"published but does not validate: {problem}"
            self.latest_grid.set_values(
                {
                    "id": metadata.id,
                    "iteration": f"{metadata.iteration:,}",
                    "steps": f"{metadata.environment_steps:,}",
                    "architecture": (
                        f"{metadata.architecture.actor} / {metadata.architecture.critic} · "
                        f"obs {metadata.architecture.obs_dim} · action {metadata.architecture.action_dim}"
                    ),
                    "created": _format_created(metadata.created_at),
                    "size": _format_size(latest.size_bytes),
                    "state": state,
                }
            )

        self.table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            row_metadata = row.metadata
            values: tuple[str, ...] = (
                row.id,
                f"{row_metadata.iteration:,}" if row_metadata else "—",
                f"{row_metadata.environment_steps:,}" if row_metadata else "—",
                _format_created(row_metadata.created_at) if row_metadata else "—",
                _flags(row_metadata),
                "valid" if row.valid else "invalid",
            )
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                if column in (1, 2):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if column == len(values) - 1 and row.problem:
                    item.setToolTip(row.problem)
                self.table.setItem(row_index, column, item)
        self.table.setFixedHeight(min(38 + max(1, len(rows)) * 30 + 4, 300))

        self.empty_label.setVisible(not rows)
        if not rows:
            self.empty_label.setText(
                f"No published checkpoint under {self.view.root}. A run publishes one when its checkpoint "
                "interval is reached; nothing is created by opening this page."
            )


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KiB"
    return f"{size_bytes / (1024 * 1024):.1f} MiB"


def _flags(metadata: CheckpointMetadata | None) -> str:
    """The two booleans a reader cares about, in one cell so the table fits."""
    if metadata is None:
        return "—"
    flags = ["resumable"] if metadata.resumable else ["inference only"]
    if metadata.is_best:
        flags.append("best")
    return ", ".join(flags)


def _format_created(value: str) -> str:
    """Show a metadata timestamp the way a person reads it, without losing the value."""
    if not value:
        return "not recorded"
    try:
        return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return value
