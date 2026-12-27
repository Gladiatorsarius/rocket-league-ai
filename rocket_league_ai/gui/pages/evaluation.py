"""The Evaluation page: evaluation metrics a run recorded, and what is not stored yet.

Per-checkpoint evaluation results are an ``evaluation_result`` event in protocol
v2, and no process writes one to disk in this milestone, so this page shows the
recorded evaluation metric series and says plainly that per-checkpoint results
are not available instead of presenting a training number as an evaluation.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QWidget

from rocket_league_ai.gui.metrics_service import MetricsService, MetricsView
from rocket_league_ai.gui.pages.scaffold import ExperimentSelector, PageScaffold, not_implemented_panel
from rocket_league_ai.gui.services import ExperimentRepository
from rocket_league_ai.gui.widgets.common import card
from rocket_league_ai.training.metrics import EVALUATION

_COLUMNS = ("Metric", "Points", "First", "Last", "Minimum", "Maximum", "Mean")


class EvaluationPage(PageScaffold):
    def __init__(
        self,
        repository: ExperimentRepository | None = None,
        service: MetricsService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Evaluation",
            "Evaluation metrics a run recorded. Training metrics are not shown here and are never "
            "presented as an evaluation result.",
            parent,
        )
        self.repository = repository if repository is not None else ExperimentRepository("experiments")
        self.service = service if service is not None else MetricsService(self.repository.root)
        self.view = MetricsView()

        self.selector_card, selector_layout = card(
            "Experiment",
            "Evaluation metrics are read from the experiment's metrics directory.",
        )
        self.selector = ExperimentSelector(self.repository)
        self.selector.selection_changed.connect(lambda name: self.refresh())
        selector_layout.addWidget(self.selector)
        self.path_label = QLabel("")
        self.path_label.setObjectName("detailCaption")
        self.path_label.setWordWrap(True)
        selector_layout.addWidget(self.path_label)

        self.body.addWidget(self.selector_card)
        self.body.addWidget(self._build_metrics_card())
        self.body.addWidget(
            not_implemented_panel(
                "Per-checkpoint evaluation results",
                "An evaluation of one checkpoint is an evaluation_result event in protocol v2, and no "
                "process runs an evaluation or stores its result in this milestone. This page therefore "
                "shows no win rate, goal count or per-checkpoint score.",
            )
        )
        self.body.addWidget(
            not_implemented_panel(
                "Starting an evaluation",
                "Evaluations are started by the supervisor, which is not part of this milestone.",
            )
        )
        self.body.addStretch(1)

        self.refresh_requested.connect(self.refresh)
        self.refresh()

    def _build_metrics_card(self) -> QWidget:
        frame, layout = card(
            "Recorded evaluation metrics",
            "Every metric in the evaluation log, with its summary computed from the recorded points only.",
        )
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
            self.view = MetricsView()
            self.path_label.setText("No experiment selected.")
            self.set_status("No experiment", "warning")
            self._fill_table()
            return
        self.view = self.service.load(entry.name)
        self.path_label.setText(str(entry.root / "metrics" / "evaluation_metrics.csv"))
        if self.view.evaluation_error is not None:
            self.set_status("Metric log error", "danger")
            self.show_error(self.view.evaluation_error)
        elif not self.view.evaluation.names():
            self.set_status("No evaluation metrics", "warning")
        else:
            count = len(self.view.evaluation.names())
            self.set_status(f"{count} evaluation metric{'s' if count != 1 else ''}", "good")
        self._fill_table()

    def _fill_table(self) -> None:
        log = self.view.log(EVALUATION)
        names = list(log.names())
        self.table.setRowCount(len(names))
        for row, name in enumerate(names):
            summary = log.summary(name)
            values = (
                name,
                f"{summary.count:,}",
                _value(summary.first),
                _value(summary.last),
                _value(summary.minimum),
                _value(summary.maximum),
                _value(summary.mean),
            )
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                if column > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column, item)
        self.table.setFixedHeight(min(38 + max(1, len(names)) * 30 + 4, 280))

        self.empty_label.setVisible(not names)
        if not names:
            self.empty_label.setText(
                "No evaluation metric has been recorded for this experiment. Nothing is estimated to fill "
                "the gap; an evaluation needs the supervisor, which is not part of this milestone."
            )


def _value(value: float | None) -> str:
    """A number a reader can act on: fixed decimals for ordinary values, exponent for tiny ones."""
    if value is None:
        return "Unavailable"
    if value != 0 and abs(value) < 0.001:
        return f"{value:.3e}"
    return f"{value:,.4f}"
