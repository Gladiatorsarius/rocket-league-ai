"""The Evaluation page: play a checkpoint, and read what the runs measured.

Two things live here, kept apart on purpose. One starts an evaluation of a
published checkpoint in its own process and shows how far it has got; the other
lists the results that were recorded, next to the settings and the environment
each one used. A cancel is shown as "cancelling" until the process says it
stopped, because that is what it is: a request, not a state.

Training metrics are never shown here as an evaluation result.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rocket_league_ai.evaluation.results import EvaluationResult
from rocket_league_ai.gui.checkpoint_service import CheckpointService
from rocket_league_ai.gui.evaluation_service import (
    EvaluationProgress,
    EvaluationService,
    EvaluationServiceError,
    QueuedRun,
)
from rocket_league_ai.gui.metrics_service import MetricsService, MetricsView
from rocket_league_ai.gui.pages.scaffold import ExperimentSelector, PageScaffold
from rocket_league_ai.gui.services import ExperimentRepository
from rocket_league_ai.gui.widgets.common import card
from rocket_league_ai.training.metrics import EVALUATION

_METRIC_COLUMNS = ("Metric", "Points", "First", "Last", "Minimum", "Maximum", "Mean")
_QUEUE_COLUMNS = ("Checkpoint", "Opponent", "Episodes", "Seed", "State")
_RESULT_COLUMNS = (
    "Checkpoint",
    "Best",
    "Opponent",
    "Episodes",
    "Win rate",
    "Goals for",
    "Goals against",
    "Draws",
    "Avg return",
    "Avg length",
    "Seed",
    "Recorded (UTC)",
)
#: How often the page asks the evaluation process what it has said.
POLL_INTERVAL_MS = 300
#: Wide enough for a checkpoint's timestamped folder name to read in full.
_CHECKPOINT_COLUMN_WIDTH = 170
#: What the opponent choice reads when the checkpoint plays alone.
_NO_OPPONENT = "none"
#: The opponent's column: narrow, with the whole id in the cell's tooltip.
_OPPONENT_COLUMN_WIDTH = 120


class EvaluationPage(PageScaffold):
    def __init__(
        self,
        repository: ExperimentRepository | None = None,
        service: MetricsService | None = None,
        evaluation_service: EvaluationService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Evaluation",
            "Play a published checkpoint without training it, and read what each run measured.",
            parent,
        )
        self.repository = (
            repository if repository is not None else ExperimentRepository("experiments")
        )
        self.service = service if service is not None else MetricsService(self.repository.root)
        self.evaluation_service = (
            evaluation_service if evaluation_service is not None else EvaluationService()
        )
        self.checkpoint_service = CheckpointService(self.repository.root)
        self.view = MetricsView()
        self.progress = EvaluationProgress()
        self.pending: list[QueuedRun] = []
        self.results: tuple[tuple[Path, EvaluationResult], ...] = ()
        self.best_path: Path | None = None

        self.selector_card, selector_layout = card(
            "Experiment",
            "An evaluation plays the selected checkpoint of this experiment in its own process.",
        )
        self.selector = ExperimentSelector(self.repository)
        self.selector.selection_changed.connect(lambda name: self._on_experiment_changed(name))
        selector_layout.addWidget(self.selector)
        self.path_label = QLabel("")
        self.path_label.setObjectName("detailCaption")
        self.path_label.setWordWrap(True)
        selector_layout.addWidget(self.path_label)

        self.body.addWidget(self.selector_card)
        self.body.addWidget(self._build_run_card())
        self.body.addWidget(self._build_queue_card())
        self.body.addWidget(self._build_results_card())
        self.body.addWidget(self._build_metrics_card())

        self._timer = QTimer(self)
        self._timer.setInterval(POLL_INTERVAL_MS)
        self._timer.timeout.connect(self._poll)

        self._show_queue()
        self.refresh_requested.connect(self.refresh)
        self.refresh()

    # -- the run ----------------------------------------------------------

    def _build_run_card(self) -> QWidget:
        frame, layout = card(
            "Run an evaluation",
            "The checkpoint plays in a separate process, so the window stays responsive and a "
            "cancel reaches the run itself. Nothing is trained and the checkpoint is not changed.",
        )
        row = QWidget()
        row_layout = QVBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(8)

        choices = QHBoxLayout()
        choices.setSpacing(8)
        self.checkpoint_combo = QComboBox()
        self.checkpoint_combo.setMinimumWidth(220)
        self.checkpoint_combo.setToolTip("The published checkpoint to play")
        choices.addWidget(QLabel("Checkpoint"))
        choices.addWidget(self.checkpoint_combo, 1)

        self.episodes_spin = QSpinBox()
        self.episodes_spin.setRange(1, 10000)
        self.episodes_spin.setValue(10)
        self.episodes_spin.setToolTip("How many episodes the checkpoint plays")
        choices.addWidget(QLabel("Episodes"))
        choices.addWidget(self.episodes_spin)

        self.seed_checkbox = QCheckBox("Fixed seed")
        self.seed_checkbox.setToolTip(
            "Repeat the same kickoff spawns every run, so two checkpoints are compared on the "
            "same conditions"
        )
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2**31 - 1)
        self.seed_spin.setValue(0)
        self.seed_spin.setEnabled(False)
        self.seed_checkbox.toggled.connect(self.seed_spin.setEnabled)
        choices.addWidget(self.seed_checkbox)
        choices.addWidget(self.seed_spin)
        row_layout.addLayout(choices)

        versus = QHBoxLayout()
        versus.setSpacing(8)
        self.opponent_combo = QComboBox()
        self.opponent_combo.setMinimumWidth(220)
        self.opponent_combo.setToolTip(
            "A published checkpoint that drives the other cars, frozen at the moment it was "
            "published. Both sides play the same episodes, so the result is a comparison."
        )
        versus.addWidget(QLabel("Opponent"))
        versus.addWidget(self.opponent_combo, 1)
        self.opponent_note = QLabel(
            "Play alone, or pick a checkpoint to play against. Its weights are loaded once and "
            "nothing is trained on either side."
        )
        self.opponent_note.setObjectName("detailCaption")
        self.opponent_note.setWordWrap(True)
        row_layout.addLayout(versus)
        row_layout.addWidget(self.opponent_note)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.start_button = QPushButton("Start evaluation")
        self.start_button.setObjectName("actionStartEvaluation")
        self.start_button.clicked.connect(self._on_start)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("actionCancelEvaluation")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._on_cancel)
        actions.addWidget(self.start_button)
        actions.addWidget(self.cancel_button)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        actions.addWidget(self.progress_bar, 1)
        row_layout.addLayout(actions)

        self.progress_label = QLabel("No evaluation has been started.")
        self.progress_label.setObjectName("detailCaption")
        self.progress_label.setWordWrap(True)
        row_layout.addWidget(self.progress_label)

        layout.addWidget(row)
        return frame

    def _on_start(self) -> None:
        self.clear_error()
        entry = self.selector.current_entry
        if entry is None:
            self.show_error("Select an experiment before evaluating a checkpoint.")
            return
        checkpoint = self.checkpoint_combo.currentText().strip()
        if not checkpoint:
            self.show_error("This experiment has no published checkpoint to evaluate yet.")
            return
        try:
            self.progress = self.evaluation_service.start(
                entry.root / "config.json",
                checkpoint,
                experiment_root=entry.root,
                episodes=self.episodes_spin.value(),
                seed=self.seed_spin.value() if self.seed_checkbox.isChecked() else None,
                opponent=self._chosen_opponent(),
            )
        except EvaluationServiceError as exc:
            self.show_error(str(exc))
            return
        self._show_progress(self.progress)
        self._timer.start()

    def _build_queue_card(self) -> QWidget:
        frame, layout = card(
            "Queue",
            "Several checkpoints can be queued and evaluated one after another, so a comparison "
            "runs on the same machine with the same settings.",
        )
        self.queue_table = QTableWidget(0, len(_QUEUE_COLUMNS))
        self.queue_table.setHorizontalHeaderLabels(list(_QUEUE_COLUMNS))
        vertical_header = self.queue_table.verticalHeader()
        if vertical_header is not None:
            vertical_header.setVisible(False)
            vertical_header.setDefaultSectionSize(30)
        self.queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.queue_table.setAlternatingRowColors(True)
        header = self.queue_table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            for column in range(1, len(_QUEUE_COLUMNS)):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.queue_table)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.add_queue_button = QPushButton("Add to queue")
        self.add_queue_button.setToolTip("Add the selected checkpoint with the settings above")
        self.add_queue_button.clicked.connect(self._on_add_to_queue)
        self.start_queue_button = QPushButton("Start queue")
        self.start_queue_button.clicked.connect(self._on_start_queue)
        self.clear_queue_button = QPushButton("Clear queue")
        self.clear_queue_button.clicked.connect(self._on_clear_queue)
        buttons.addWidget(self.add_queue_button)
        buttons.addWidget(self.start_queue_button)
        buttons.addWidget(self.clear_queue_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.queue_label = QLabel("Nothing is queued.")
        self.queue_label.setObjectName("detailCaption")
        self.queue_label.setWordWrap(True)
        layout.addWidget(self.queue_label)
        layout.addStretch(1)
        frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        return frame

    def _chosen_opponent(self) -> str | None:
        """The checkpoint the run plays against, or None when it plays alone."""
        chosen = self.opponent_combo.currentText().strip()
        return None if not chosen or chosen == _NO_OPPONENT else chosen

    def _on_add_to_queue(self) -> None:
        self.clear_error()
        checkpoint = self.checkpoint_combo.currentText().strip()
        if not checkpoint:
            self.show_error("Select a checkpoint before queueing it.")
            return
        self.pending.append(
            QueuedRun(
                checkpoint=checkpoint,
                episodes=self.episodes_spin.value(),
                seed=self.seed_spin.value() if self.seed_checkbox.isChecked() else None,
                opponent=self._chosen_opponent(),
            )
        )
        self._show_queue()

    def _on_start_queue(self) -> None:
        entry = self.selector.current_entry
        if entry is None:
            self.show_error("Select an experiment before starting the queue.")
            return
        if not self.pending:
            self.show_error("Queue a checkpoint first.")
            return
        try:
            self.evaluation_service.enqueue(
                entry.root / "config.json", tuple(self.pending), experiment_root=entry.root
            )
        except EvaluationServiceError as exc:
            self.show_error(str(exc))
            return
        self.pending.clear()
        self._show_queue()
        self._timer.start()

    def _on_clear_queue(self) -> None:
        self.pending.clear()
        self.evaluation_service.clear_queue()
        self._show_queue()

    def _show_queue(self) -> None:
        queued = [*self.evaluation_service.queue(), *self.pending]
        self.queue_table.setRowCount(len(queued))
        for row, item in enumerate(queued):
            values = (
                item.checkpoint,
                item.opponent or _NO_OPPONENT,
                str(item.episodes) if item.episodes else "the default",
                "none" if item.seed is None else str(item.seed),
                "waiting (not started)" if item in self.pending else item.state,
            )
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                self.queue_table.setItem(row, column, cell)
        self.queue_table.setFixedHeight(min(38 + len(queued) * 30 + 4, 240))
        waiting = sum(1 for item in queued if item.state == "waiting" or item in self.pending)
        running = sum(1 for item in queued if item.state == "running")
        if not queued:
            self.queue_label.setText("Nothing is queued.")
        else:
            parts = [f"{len(queued)} queued"]
            if waiting:
                parts.append(f"{waiting} waiting")
            if running:
                parts.append("one running")
            self.queue_label.setText(", ".join(parts) + ". Runs go one at a time.")
        self.start_queue_button.setEnabled(bool(self.pending))
        self.clear_queue_button.setEnabled(bool(queued))
        self.add_queue_button.setEnabled(self.checkpoint_combo.count() > 0)

    def _on_cancel(self) -> None:
        try:
            self.progress = self.evaluation_service.cancel()
        except EvaluationServiceError as exc:
            self.show_error(str(exc))
            return
        self._show_progress(self.progress)

    def _poll(self) -> None:
        self.progress = self.evaluation_service.poll()
        self._show_progress(self.progress)
        self._show_queue()
        if not self.progress.active:
            self._timer.stop()
            if self.progress.state == "finished":
                self.refresh_results()
            elif self.progress.state == "failed":
                self.show_error(self.progress.message)

    def _show_progress(self, progress: EvaluationProgress) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(round(progress.fraction * 100))
        # The bar carries the percentage only; the episode count lives in the label below
        # it, where a long count cannot collide with the bar's own text.
        self.progress_bar.setFormat("%p%")
        self.start_button.setEnabled(not progress.active)
        self.cancel_button.setEnabled(progress.state == "running")
        self.checkpoint_combo.setEnabled(not progress.active)
        self.episodes_spin.setEnabled(not progress.active)
        self.seed_checkbox.setEnabled(not progress.active)
        self.seed_spin.setEnabled(not progress.active and self.seed_checkbox.isChecked())
        self.progress_label.setText(self._progress_text(progress))
        if progress.state == "idle":
            # Nothing has been run, so the badge says what the page itself holds.
            self._set_page_status()
            return
        tone = {
            "running": "good",
            "cancelling": "warning",
            "finished": "good",
            "cancelled": "warning",
            "failed": "danger",
        }.get(progress.state, "neutral")
        self.set_status(progress.state.capitalize(), tone)

    @staticmethod
    def _progress_text(progress: EvaluationProgress) -> str:
        if progress.state == "idle":
            return "No evaluation has been started."
        if progress.state == "cancelling":
            return _with_measurements(
                f"{progress.message or 'cancelling'} - {progress.completed} of "
                f"{progress.total} episodes played",
                progress,
            )
        if progress.state == "running":
            return _with_measurements(
                f"{progress.message} - {progress.completed} of {progress.total} episodes",
                progress,
            )
        return progress.message or progress.state

    # -- the results ------------------------------------------------------

    def _build_results_card(self) -> QWidget:
        frame, layout = card(
            "Recorded results",
            "Every evaluation stored for this experiment, newest first, with the settings and the "
            "environment it was run with.",
        )
        self.results_table = QTableWidget(0, len(_RESULT_COLUMNS))
        self.results_table.setHorizontalHeaderLabels(list(_RESULT_COLUMNS))
        vertical_header = self.results_table.verticalHeader()
        if vertical_header is not None:
            vertical_header.setVisible(False)
            vertical_header.setDefaultSectionSize(30)
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.setMinimumHeight(90)
        self.results_table.setMaximumHeight(260)
        header = self.results_table.horizontalHeader()
        if header is not None:
            # A checkpoint is named by its timestamped folder, which is long: the name gets a
            # width that holds one in full, and the mark beside it is fixed and narrow. The
            # other columns size to their contents, so the table scrolls rather than hides a
            # name when the window is narrower than the row.
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
            header.resizeSection(0, _CHECKPOINT_COLUMN_WIDTH)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
            header.resizeSection(1, 44)
            header.setMinimumSectionSize(44)
            # The opponent is a second timestamped name; it gets a fixed narrow column and
            # its tooltip carries the whole id, so one more column cannot push the row off
            # the edge of a narrow window.
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
            header.resizeSection(2, _OPPONENT_COLUMN_WIDTH)
            for column in range(3, len(_RESULT_COLUMNS)):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.results_table)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.mark_best_button = QPushButton("Mark best")
        self.mark_best_button.setToolTip(
            "Record this result as the best one for the experiment. It is your choice, not a score."
        )
        self.mark_best_button.clicked.connect(self._on_mark_best)
        self.clear_best_button = QPushButton("Clear best")
        self.clear_best_button.clicked.connect(self._on_clear_best)
        buttons.addWidget(self.mark_best_button)
        buttons.addWidget(self.clear_best_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.results_label = QLabel("")
        self.results_label.setObjectName("detailCaption")
        self.results_label.setWordWrap(True)
        layout.addWidget(self.results_label)
        return frame

    def refresh_results(self) -> None:
        entry = self.selector.current_entry
        if entry is None:
            self.results = ()
            self.best_path = None
        else:
            self.results = self.evaluation_service.entries(entry.root)
            self.best_path = self.evaluation_service.best(entry.root)
        self.results_table.setRowCount(len(self.results))
        for row, (path, result) in enumerate(self.results):
            values = _result_values(result)
            values = (values[0], "best" if path == self.best_path else "", *values[1:])
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                if column == 2 and value != _NO_OPPONENT:
                    item.setToolTip(value)
                self.results_table.setItem(row, column, item)
        self.mark_best_button.setEnabled(bool(self.results))
        self.clear_best_button.setEnabled(self.best_path is not None)
        if entry is None:
            self.results_label.setText("No experiment selected.")
        elif not self.results:
            self.results_label.setText(
                "No evaluation has been recorded for this experiment yet. A win rate appears here "
                "only after a run measured one."
            )
        else:
            self.results_label.setText(
                f"{len(self.results)} recorded evaluation{'s' if len(self.results) != 1 else ''}. "
                "Small numbers of episodes are not evidence of model quality."
            )

    def _selected_result_path(self) -> Path | None:
        row = self.results_table.currentRow()
        if 0 <= row < len(self.results):
            return self.results[row][0]
        return None

    def _on_mark_best(self) -> None:
        entry = self.selector.current_entry
        path = self._selected_result_path()
        if entry is None or path is None:
            self.show_error("Select a recorded result first.")
            return
        try:
            self.evaluation_service.mark_best(entry.root, path)
        except EvaluationServiceError as exc:
            self.show_error(str(exc))
            return
        self.refresh_results()

    def _on_clear_best(self) -> None:
        entry = self.selector.current_entry
        if entry is None:
            return
        self.evaluation_service.clear_best(entry.root)
        self.refresh_results()

    # -- the recorded metric series --------------------------------------

    def _build_metrics_card(self) -> QWidget:
        frame, layout = card(
            "Recorded evaluation metrics",
            "Every metric in the evaluation log, with its summary computed from the recorded points only.",
        )
        self.table = QTableWidget(0, len(_METRIC_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(_METRIC_COLUMNS))
        vertical_header = self.table.verticalHeader()
        if vertical_header is not None:
            vertical_header.setVisible(False)
            vertical_header.setDefaultSectionSize(30)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(90)
        self.table.setMaximumHeight(260)
        header = self.table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            for column in range(1, len(_METRIC_COLUMNS)):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table)

        self.empty_label = QLabel("")
        self.empty_label.setObjectName("detailCaption")
        self.empty_label.setWordWrap(True)
        self.empty_label.setVisible(False)
        layout.addWidget(self.empty_label)
        return frame

    # -- page refresh -----------------------------------------------------

    def _on_experiment_changed(self, name: str) -> None:
        self._fill_checkpoints()
        self.refresh_results()
        self.refresh()

    def _fill_checkpoints(self) -> None:
        previous = self.checkpoint_combo.currentText()
        previous_opponent = self.opponent_combo.currentText()
        self.checkpoint_combo.clear()
        self.opponent_combo.clear()
        entry = self.selector.current_entry
        if entry is None:
            return
        view = self.checkpoint_service.load(entry.name)
        usable = [row.id for row in view.rows if row.valid]
        self.checkpoint_combo.addItems(usable)
        self.opponent_combo.addItems([_NO_OPPONENT, *usable])
        if previous_opponent in [*usable, _NO_OPPONENT]:
            self.opponent_combo.setCurrentText(previous_opponent)
        if previous in usable:
            self.checkpoint_combo.setCurrentText(previous)
        elif view.latest_id in usable:
            self.checkpoint_combo.setCurrentText(str(view.latest_id))
        self.start_button.setEnabled(bool(usable) and not self.progress.active)
        if not usable and self.progress.state == "idle":
            self.progress_label.setText(_no_checkpoint_message(len(view.rows)))

    def refresh(self) -> None:
        self.clear_error()
        self.selector.refresh()
        self._fill_checkpoints()
        entry = self.selector.current_entry
        if entry is None:
            self.view = MetricsView()
            self.path_label.setText("No experiment selected.")
            self.results = ()
            self.best_path = None
            self.results_table.setRowCount(0)
            self.results_label.setText("No experiment selected.")
            self._fill_table()
            self._set_page_status()
            return
        self.view = self.service.load(entry.name)
        self.path_label.setText(str(entry.root / "evaluations"))
        self.refresh_results()
        if self.view.evaluation_error is not None:
            self.show_error(self.view.evaluation_error)
        self._fill_table()
        self._set_page_status()

    def _set_page_status(self) -> None:
        """What the badge says when no evaluation is running."""
        if self.selector.current_entry is None:
            self.set_status("No experiment", "warning")
            return
        if self.view.evaluation_error is not None:
            self.set_status("Metric log error", "danger")
            return
        if self.results:
            self.set_status(
                f"{len(self.results)} recorded result{'s' if len(self.results) != 1 else ''}", "good"
            )
            return
        count = len(self.view.evaluation.names())
        if not count:
            self.set_status("No evaluation metrics", "warning")
            return
        self.set_status(f"{count} evaluation metric{'s' if count != 1 else ''}", "good")

    def _fill_table(self) -> None:
        log = self.view.log(EVALUATION)
        names = list(log.names())
        self.table.setRowCount(len(names))
        for row, name in enumerate(names):
            summary = log.summary(name)
            values = (
                name,
                str(summary.count),
                _format_metric(summary.first),
                _format_metric(summary.last),
                _format_metric(summary.minimum),
                _format_metric(summary.maximum),
                _format_metric(summary.mean),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                self.table.setItem(row, column, item)
        self.empty_label.setVisible(not names)
        if not names:
            self.empty_label.setText(
                "No evaluation metrics have been recorded for this experiment. A metric appears "
                "here once something measured it; nothing is filled in to look complete."
            )


def _no_checkpoint_message(found: int) -> str:
    """Why there is nothing to evaluate: none published, or none that loads."""
    if found:
        return (
            f"This experiment has {found} checkpoint{'s' if found != 1 else ''} on disk, but none "
            "of them can be loaded, so there is nothing to evaluate. Open Checkpoints to see what "
            "is wrong with them."
        )
    return "This experiment has no published checkpoint yet, so there is nothing to evaluate."


def _with_measurements(text: str, progress: EvaluationProgress) -> str:
    """The line under the bar: what it has measured so far, when it has measured anything."""
    if progress.average_return is not None:
        text += f", average return so far {progress.average_return:.3f}"
    if progress.win_rate is not None:
        text += f", win rate so far {progress.win_rate:.2f}"
    return text


def _result_values(result: EvaluationResult) -> tuple[str, ...]:
    summary = result.summary
    return (
        result.checkpoint,
        result.settings.opponent or _NO_OPPONENT,
        str(summary.episodes),
        _format_rate(summary.win_rate),
        _format_count(summary.goals_for),
        _format_count(summary.goals_against),
        _format_count(summary.draw_count),
        _format_number(summary.average_return),
        _format_number(summary.average_length),
        "none" if result.settings.seed is None else str(result.settings.seed),
        _format_moment(result.created_at),
    )


def _format_moment(value: str) -> str:
    """A recorded moment as a person reads it: the date and the time, in UTC (the header says so)."""
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return value
    if moment.tzinfo is not None:
        moment = moment.astimezone(UTC)
    return moment.strftime("%Y-%m-%d %H:%M")


def _format_metric(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.4f}"


def _format_number(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.3f}"


def _format_rate(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.2f}"


def _format_count(value: int | None) -> str:
    return "not measured" if value is None else str(value)
