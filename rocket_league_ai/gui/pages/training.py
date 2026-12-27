"""The Training page: the configured plan, the live numbers, and the command set.

The plan comes from the experiment configuration, the live numbers from the
dashboard source the GUI already has, and the command list from the protocol
schema. A command the GUI cannot send yet is marked as such instead of being
offered as a working button.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QWidget

from rocket_league_ai.communication.messages import COMMANDS
from rocket_league_ai.config.models import CheckpointConfig
from rocket_league_ai.dashboard.models import DashboardDataSource, DashboardSnapshot, SourceNotReady
from rocket_league_ai.environment.training_packs import PackError, load_packs
from rocket_league_ai.gui.pages.dashboard import format_duration
from rocket_league_ai.gui.pages.scaffold import ExperimentSelector, PageScaffold, not_implemented_panel
from rocket_league_ai.gui.services import ExperimentEntry, ExperimentRepository
from rocket_league_ai.gui.widgets.common import DetailGrid, card

_PROTOCOL_COLUMNS = ("Command", "Payload", "State")


#: The commands a process actually acts on today. The rest are in the protocol and do
#: nothing yet, and the page says so rather than implying the whole set works.
EXECUTED_COMMANDS = frozenset(
    {"start_training", "stop_training", "start_evaluation", "cancel_evaluation"}
)


def _checkpoint_cadence(checkpoints: CheckpointConfig) -> str:
    """How often a run saves a checkpoint, and how many it keeps."""
    if checkpoints.keep_latest == 0:
        # prune() always keeps the best one, so 0 keeps the best and nothing else.
        keeping = "keeping only the best checkpoint"
    else:
        keeping = f"keeping the latest {checkpoints.keep_latest} and the best"
    return f"every {checkpoints.every_iterations:,} iterations, {keeping}"


def _ppo_values_in_effect(config_overrides: dict, trajectory_overrides: dict | None = None) -> str:
    """The values the learner and the trajectory processor will actually use."""
    from rocket_league_ai.training.ppo import effective_overrides, trajectory_processor_overrides

    learner = effective_overrides(config_overrides)
    parts = [
        ", ".join(f"{key}={value}" for key, value in sorted(learner.items()))
        if learner
        else "the learner's own defaults"
    ]
    returns = trajectory_processor_overrides(trajectory_overrides)
    if returns:
        parts.append("returns: " + ", ".join(f"{key}={value}" for key, value in sorted(returns.items())))
    return "; ".join(parts)


class TrainingPage(PageScaffold):
    def __init__(
        self,
        repository: ExperimentRepository | None = None,
        data_source: DashboardDataSource | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Training",
            "The training plan this experiment configures, and the numbers the running process reports.",
            parent,
        )
        self.repository = repository if repository is not None else ExperimentRepository("experiments")
        self.data_source = data_source
        self.snapshot: DashboardSnapshot | None = None

        self.selector_card, selector_layout = card(
            "Experiment",
            "The plan comes from the selected experiment's configuration file.",
        )
        self.selector = ExperimentSelector(self.repository)
        self.selector.selection_changed.connect(lambda name: self.refresh())
        selector_layout.addWidget(self.selector)

        self.body.addWidget(self.selector_card)
        self.body.addWidget(self._build_live_card())
        self.body.addWidget(self._build_plan_card())
        self.body.addWidget(self._build_protocol_card())
        self.body.addWidget(
            not_implemented_panel(
                "Starting and steering a run",
                "Training is started and steered in the Dashboard. The supervisor process that would "
                "execute the protocol v2 commands below is not part of this milestone.",
            )
        )
        self.body.addStretch(1)

        self.refresh_requested.connect(self.refresh)
        self.refresh()

    def _build_live_card(self) -> QWidget:
        frame, layout = card(
            "Live state",
            "A snapshot from the last refresh: this card does not poll, so press Refresh for a newer one.",
        )
        self.live_label = QLabel("")
        self.live_label.setObjectName("detailValue")
        self.live_label.setWordWrap(True)
        layout.addWidget(self.live_label)
        self.live_grid = DetailGrid(
            {
                "status": "Status",
                "iteration": "PPO iteration",
                "steps": "Environment steps",
                "episodes": "Episodes",
                "elapsed": "Elapsed",
                "eta": "Estimated remaining",
                "throughput": "Steps per second",
                "environments": "Parallel environments",
            },
            caption_width=160,
        )
        layout.addWidget(self.live_grid)
        return frame

    def _build_plan_card(self) -> QWidget:
        frame, layout = card("Plan", "What the configuration asks the training process to do.")
        self.plan_grid = DetailGrid(
            {
                "target": "Target iterations",
                "timesteps": "Timesteps per iteration",
                "checkpoints": "Checkpoint cadence",
                "environments": "Parallel environments",
                "device": "Device",
                "seed": "Seed",
                "ppo": "PPO overrides",
                "tick_skip": "Tick skip",
                "team_size": "Team size",
                "packs": "Training packs",
                "episodes": "Evaluation episodes",
            },
            caption_width=160,
        )
        layout.addWidget(self.plan_grid)
        self.plan_badge = QLabel("")
        self.plan_badge.setObjectName("detailCaption")
        self.plan_badge.setWordWrap(True)
        layout.addWidget(self.plan_badge)
        return frame

    def _build_protocol_card(self) -> QWidget:
        frame, layout = card(
            "Protocol v2 commands",
            "The command set the supervisor protocol defines, and which of them a process acts on. "
            "Only the executed ones are offered as controls on this page.",
        )
        self.protocol_table = QTableWidget(0, len(_PROTOCOL_COLUMNS))
        self.protocol_table.setHorizontalHeaderLabels(list(_PROTOCOL_COLUMNS))
        vertical_header = self.protocol_table.verticalHeader()
        if vertical_header is not None:
            vertical_header.setVisible(False)
            vertical_header.setDefaultSectionSize(28)
        self.protocol_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.protocol_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.protocol_table.setAlternatingRowColors(True)
        header = self.protocol_table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.protocol_table.setRowCount(len(COMMANDS))
        for row, (name, payload) in enumerate(sorted(COMMANDS.items())):
            fields = ", ".join(sorted(payload)) or "none"
            state = (
                "executed by the supervisor"
                if name in EXECUTED_COMMANDS
                else "declared, not executed"
            )
            for column, text in enumerate((name, fields, state)):
                item = QTableWidgetItem(text)
                if column == 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.protocol_table.setItem(row, column, item)
        self.protocol_table.setFixedHeight(min(38 + len(COMMANDS) * 28 + 4, 300))
        layout.addWidget(self.protocol_table)
        return frame

    def refresh(self) -> None:
        self.clear_error()
        self.selector.refresh()
        self._update_plan(self.selector.current_entry)
        self._update_live()

    def _update_plan(self, entry: ExperimentEntry | None) -> None:
        if entry is None:
            self.plan_grid.set_values(dict.fromkeys(self.plan_grid.values, "Unavailable"))
            self.plan_badge.setText("No experiment selected.")
            return
        if entry.error is not None:
            self.plan_grid.set_values(dict.fromkeys(self.plan_grid.values, "Unavailable"))
            self.plan_badge.setText(f"The configuration file could not be read: {entry.error}")
            self.show_error(entry.error)
            return
        if entry.config is None:
            self.plan_grid.set_values(dict.fromkeys(self.plan_grid.values, "Unavailable"))
            self.plan_badge.setText(
                f"{entry.config_path} does not exist yet, so there is no plan to show."
            )
            return
        config = entry.config
        training = config.training
        self.plan_grid.set_values(
            {
                "target": f"{training.target_iterations:,}",
                "timesteps": f"{training.timesteps_per_iteration:,}",
                "checkpoints": _checkpoint_cadence(config.checkpoints),
                "environments": f"{training.parallel_envs:,}",
                "device": training.device,
                "seed": "not set" if training.seed is None else str(training.seed),
                "ppo": _ppo_values_in_effect(training.ppo.overrides, training.trajectory),
                "tick_skip": str(config.environment.tick_skip),
                "team_size": str(config.environment.team_size),
                "packs": self._packs_text(),
                "episodes": str(config.evaluation.episodes),
            }
        )
        issues = config.issues()
        self.plan_badge.setText(
            f"The configuration model reports {len(issues)} problem{'s' if len(issues) != 1 else ''} for this file."
            if issues
            else "The configuration model reports no problems for this file."
        )

    def _packs_text(self) -> str:
        """The starting setups a run mixes, read from the packs file."""
        try:
            packs = load_packs()
        except PackError as exc:
            return f"unreadable: {exc}"
        if not packs:
            return "none, every episode starts at a kickoff"
        return ", ".join(f"{pack.name} (weight {pack.weight:g})" for pack in packs)

    def _update_live(self) -> None:
        if self.data_source is None:
            self.set_status("No training source", "warning")
            self.live_label.setText("This page was opened without a training source.")
            self.live_grid.set_values(dict.fromkeys(self.live_grid.values, "Unavailable"))
            return
        try:
            snapshot = self.data_source.snapshot()
        except SourceNotReady:
            self.set_status("Waiting for the worker", "warning")
            self.live_label.setText("The training worker has not reported yet.")
            self.live_grid.set_values(dict.fromkeys(self.live_grid.values, "Unavailable"))
            return
        except Exception as exc:  # keep the page alive and say what happened
            self.set_status("Training source error", "danger")
            self.show_error(str(exc))
            self.live_grid.set_values(dict.fromkeys(self.live_grid.values, "Unavailable"))
            return
        self.snapshot = snapshot
        tone = _STATUS_TONES.get(snapshot.training_status.value, "neutral")
        self.set_status(snapshot.training_status.value.capitalize(), tone)
        self.live_label.setText(
            f"{snapshot.experiment_name or 'Unnamed experiment'} · "
            + ("demo data (fake values)" if snapshot.is_demo else "reported by the connected process")
        )
        target = f" of {snapshot.target_iterations:,}" if snapshot.target_iterations else ""
        self.live_grid.set_values(
            {
                "status": snapshot.training_status.value.capitalize(),
                "iteration": f"{snapshot.ppo_iteration:,}{target}",
                "steps": f"{snapshot.total_environment_steps:,}",
                "episodes": f"{snapshot.total_episodes:,}",
                "elapsed": format_duration(snapshot.elapsed_seconds),
                "eta": format_duration(snapshot.eta_seconds),
                "throughput": f"{snapshot.steps_per_second:,.1f}",
                "environments": f"{snapshot.parallel_environments:,}",
            }
        )


_STATUS_TONES = {
    "idle": "neutral",
    "starting": "info",
    "running": "good",
    "pausing": "warning",
    "paused": "warning",
    "stopping": "warning",
    "completed": "info",
    "failed": "danger",
}
