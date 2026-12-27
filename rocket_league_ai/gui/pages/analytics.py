"""The Analytics page: metric series a run recorded, training and evaluation kept apart.

The numbers come from the metric logs the run wrote to disk. Nothing is
interpolated, and a metric a run never recorded is shown as unavailable.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QWidget

from rocket_league_ai.gui.metrics_service import MetricsService, MetricsView
from rocket_league_ai.gui.pages.scaffold import ExperimentSelector, PageScaffold, not_implemented_panel
from rocket_league_ai.gui.services import ExperimentRepository
from rocket_league_ai.gui.widgets.common import DetailGrid, TrendChart, card, divider, eyebrow
from rocket_league_ai.training.metrics import EVALUATION, TRAINING, MetricSummary

_KINDS = (("training", TRAINING, "Training metrics"), ("evaluation", EVALUATION, "Evaluation metrics"))


class AnalyticsPage(PageScaffold):
    def __init__(
        self,
        repository: ExperimentRepository | None = None,
        service: MetricsService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Analytics",
            "Metric series recorded by a run. Training and evaluation metrics are kept apart.",
            parent,
        )
        self.repository = repository if repository is not None else ExperimentRepository("experiments")
        self.service = service if service is not None else MetricsService(self.repository.root)
        self.view = MetricsView()
        self.kind = TRAINING
        self.metric_name: str | None = None

        self.selector_card, selector_layout = card(
            "Experiment",
            "Metric logs are read from the experiment's metrics directory.",
        )
        self.selector = ExperimentSelector(self.repository)
        self.selector.selection_changed.connect(lambda name: self.refresh())
        selector_layout.addWidget(self.selector)
        self.files_label = QLabel("")
        self.files_label.setObjectName("detailCaption")
        self.files_label.setWordWrap(True)
        selector_layout.addWidget(self.files_label)

        self.body.addWidget(self.selector_card)
        self.body.addWidget(self._build_series_card())
        self.body.addWidget(self._build_summary_card())
        self.body.addWidget(
            not_implemented_panel(
                "Live metric streaming",
                "This page reads the metric logs a run wrote to disk. Receiving metrics as they are "
                "produced needs the supervisor process, which is not part of this milestone.",
            )
        )
        self.body.addStretch(1)

        self.refresh_requested.connect(self.refresh)
        self.refresh()

    def _build_series_card(self) -> QWidget:
        frame, layout = card("Metric series", "One recorded metric at a time, in iteration order.")
        row = QHBoxLayout()
        row.setSpacing(8)
        self.kind_picker = QComboBox()
        self.kind_picker.addItems([label for _, _, label in _KINDS])
        self.kind_picker.currentIndexChanged.connect(lambda index: self._on_kind_changed(index))
        self.metric_picker = QComboBox()
        self.metric_picker.setMinimumWidth(200)
        self.metric_picker.currentTextChanged.connect(lambda name: self._on_metric_changed(name))
        row.addWidget(self.kind_picker)
        row.addWidget(self.metric_picker)
        row.addStretch(1)
        layout.addLayout(row)

        self.series_label = QLabel("")
        self.series_label.setObjectName("detailCaption")
        self.series_label.setWordWrap(True)
        layout.addWidget(self.series_label)

        self.chart = TrendChart()
        layout.addWidget(self.chart)
        return frame

    def _build_summary_card(self) -> QWidget:
        frame, layout = card(
            "Summary",
            "Computed from the recorded points of the selected metric. A metric with no points is unavailable.",
        )
        self.summary_grid = DetailGrid(
            {
                "points": "Recorded points",
                "first": "First value",
                "last": "Last value",
                "min": "Minimum",
                "max": "Maximum",
                "mean": "Mean",
            },
            caption_width=140,
        )
        layout.addWidget(self.summary_grid)
        layout.addWidget(divider())
        layout.addWidget(eyebrow("RECORDED METRICS"))
        self.names_label = QLabel("")
        self.names_label.setObjectName("detailValue")
        self.names_label.setWordWrap(True)
        layout.addWidget(self.names_label)
        return frame

    def refresh(self) -> None:
        self.clear_error()
        self.selector.refresh()
        entry = self.selector.current_entry
        if entry is None:
            self.view = MetricsView()
            self.files_label.setText("No experiment selected.")
            self.set_status("No experiment", "warning")
            self._apply()
            return
        self.view = self.service.load(entry.name)
        if self.view.files:
            self.files_label.setText(" · ".join(str(path) for path in self.view.files))
        else:
            self.files_label.setText(
                f"No metric log under {entry.root / 'metrics'}. Nothing has recorded a metric there yet."
            )
        if self.view.first_error is not None:
            self.set_status("Metric log error", "danger")
            self.show_error(self.view.first_error)
        elif not self.view.has_data:
            self.set_status("No metrics recorded", "warning")
        else:
            points = len(self.view.training) + len(self.view.evaluation)
            self.set_status(f"{points} recorded iteration{'s' if points != 1 else ''}", "good")
        self._apply()

    def _apply(self) -> None:
        log = self.view.log(self.kind)
        names = list(log.names())
        self.metric_picker.blockSignals(True)
        self.metric_picker.clear()
        self.metric_picker.addItems(names)
        if self.metric_name in names:
            self.metric_picker.setCurrentText(self.metric_name)
        self.metric_picker.blockSignals(False)
        if self.metric_name not in names:
            self.metric_name = names[0] if names else None
        self._update_series()

        self.names_label.setText(
            f"Training: {_names_text(self.view, TRAINING)}\nEvaluation: {_names_text(self.view, EVALUATION)}"
        )

    def _on_kind_changed(self, index: int) -> None:
        if 0 <= index < len(_KINDS):
            self.kind = _KINDS[index][1]
        self.metric_name = None
        self._apply()

    def _on_metric_changed(self, name: str) -> None:
        self.metric_name = name or None
        self._update_series()

    def _update_series(self) -> None:
        log = self.view.log(self.kind)
        if self.metric_name is None:
            self.chart.set_points([])
            self.chart.setAccessibleDescription("No metric selected")
            self.series_label.setText("No metric recorded in this log.")
            self.summary_grid.set_values(dict.fromkeys(self.summary_grid.values, "Unavailable"))
            return
        points = log.series(self.metric_name)
        self.chart.set_points(points)
        summary: MetricSummary = log.summary(self.metric_name)
        self.chart.setAccessibleDescription(
            f"{summary.count} points of {self.metric_name}; last {summary.last:.4f} at iteration {points[-1][0]:,}"
            if points
            else "No points"
        )
        stopped = " · reading stopped early: the log has a problem" if self.view.error(self.kind) else ""
        self.series_label.setText(
            f"{self.metric_name} · {summary.count} points · "
            f"iterations {points[0][0]:,} to {points[-1][0]:,}{stopped}"
            if points
            else f"{self.metric_name} has no recorded points.{stopped}"
        )
        self.summary_grid.set_values(
            {
                "points": f"{summary.count:,}",
                "first": _value(summary.first),
                "last": _value(summary.last),
                "min": _value(summary.minimum),
                "max": _value(summary.maximum),
                "mean": _value(summary.mean),
            }
        )


def _value(value: float | None) -> str:
    """A number a reader can act on: fixed decimals for ordinary values, exponent for tiny ones."""
    if value is None:
        return "Unavailable"
    if value != 0 and abs(value) < 0.001:
        return f"{value:.3e}"
    return f"{value:,.4f}"


def _names_text(view: MetricsView, kind: str) -> str:
    if view.error(kind) is not None:
        return "could not be read"
    names = ", ".join(view.log(kind).names())
    return names or "none recorded"
