from __future__ import annotations

from datetime import datetime

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rocket_league_ai.dashboard.models import (
    DashboardSnapshot,
    NetworkSummary,
    ProcessInfo,
    ProcessState,
    Severity,
    TrainingStatus,
)
from rocket_league_ai.dashboard.rewards import dominant_reward_share, share_rows
from rocket_league_ai.gui.styles.theme import COLORS
from rocket_league_ai.gui.widgets.common import (
    DetailGrid,
    MetricCard,
    ResourceBar,
    StatusBadge,
    TrendChart,
)

_STATUS_TONES = {
    TrainingStatus.IDLE: "neutral",
    TrainingStatus.STARTING: "info",
    TrainingStatus.RUNNING: "good",
    TrainingStatus.PAUSING: "warning",
    TrainingStatus.PAUSED: "warning",
    TrainingStatus.STOPPING: "warning",
    TrainingStatus.COMPLETED: "info",
    TrainingStatus.FAILED: "danger",
}

_PROCESS_TONES = {
    ProcessState.RUNNING: ("Running", "good"),
    ProcessState.STOPPED: ("Stopped", "neutral"),
    ProcessState.UNAVAILABLE: ("Unavailable", "warning"),
    ProcessState.ERROR: ("Error", "danger"),
}

_ALLOWED_COMMANDS = {
    TrainingStatus.IDLE: {"start"},
    TrainingStatus.STARTING: {"stop"},
    TrainingStatus.RUNNING: {"pause", "stop"},
    TrainingStatus.PAUSING: {"stop"},
    TrainingStatus.PAUSED: {"resume", "stop"},
    TrainingStatus.STOPPING: set(),
    TrainingStatus.COMPLETED: {"start"},
    TrainingStatus.FAILED: {"start"},
}


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "Unavailable"
    total = round(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {remaining_seconds:02d}s"
    return f"{remaining_seconds}s"


def _set_style_role(widget: QLabel, name: str) -> None:
    """Swap a label between stylesheet roles, repolishing so the rule applies."""
    if widget.objectName() == name:
        return
    widget.setObjectName(name)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)


def _format_datetime(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M")


def _card(
    title: str, subtitle: str = "", chip: QLabel | None = None
) -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)

    title_row = QHBoxLayout()
    title_row.setSpacing(8)
    title_label = QLabel(title)
    title_label.setObjectName("sectionTitle")
    title_row.addWidget(title_label)
    if chip is not None:
        title_row.addWidget(chip, 0, Qt.AlignmentFlag.AlignVCenter)
    title_row.addStretch(1)
    layout.addLayout(title_row)
    if subtitle:
        subtitle_label = QLabel(subtitle)
        subtitle_label.setObjectName("sectionSubtitle")
        subtitle_label.setWordWrap(True)
        layout.addWidget(subtitle_label)
    return card, layout


def _eyebrow(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("sectionEyebrow")
    return label


def _divider() -> QFrame:
    divider = QFrame()
    divider.setObjectName("divider")
    divider.setFixedHeight(1)
    return divider


class NetworkCard(QFrame):
    def __init__(self, role: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.role = role
        self.setObjectName("subCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        self.role_label = QLabel(f"{role} network")
        self.role_label.setObjectName("sectionTitle")
        self.compatibility_badge = StatusBadge("Not selected", "neutral")
        header.addWidget(self.role_label)
        header.addStretch(1)
        header.addWidget(self.compatibility_badge)
        layout.addLayout(header)

        self.details = DetailGrid(
            {
                "name": "Implementation",
                "module": "Module",
                "parameters": "Parameters",
                "observation": "Observation dim",
                "output": "Output dim",
                "action_space": "Action space",
                "notes": "Notes",
            },
            caption_width=90,
        )
        layout.addWidget(self.details)

    def set_network(self, network: NetworkSummary | None) -> None:
        if network is None:
            self.compatibility_badge.set_status("Unavailable", "neutral")
            self.details.set_values(dict.fromkeys(self.details.values, "—"))
            return
        module_display = network.module_path
        if ":" in module_display:
            module_display = module_display.replace(":", ":\n", 1)
        self.details.set_values(
            {
                "name": network.name,
                "module": module_display,
                "parameters": f"{network.parameter_count:,}",
                "observation": str(network.observation_dimension),
                "output": str(network.output_dimension),
                "action_space": network.action_space,
                "notes": network.notes or "—",
            }
        )
        if network.compatible:
            self.compatibility_badge.set_status("Compatible", "good")
        else:
            self.compatibility_badge.set_status("Incompatible", "danger")


class DashboardPage(QWidget):
    command_requested = pyqtSignal(str)
    refresh_requested = pyqtSignal()
    open_viewer_requested = pyqtSignal()
    open_logs_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.snapshot: DashboardSnapshot | None = None
        self._chips: dict[str, QLabel] = {}
        self._supported_commands: frozenset[str] = frozenset({"start", "pause", "resume", "stop"})
        self._events_cache: tuple | None = None
        self._rewards_cache: tuple | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 14)
        root.setSpacing(12)

        self.error_banner = QLabel("")
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.setVisible(False)
        root.addWidget(self.error_banner)

        root.addLayout(self._build_header())
        root.addWidget(self._build_action_bar())

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        content.setObjectName("dashboardContent")
        self.content_layout = QVBoxLayout(content)
        self.content_layout.setContentsMargins(0, 0, 6, 6)
        self.content_layout.setSpacing(14)

        self.content_layout.addWidget(self._build_overview_card())
        self.content_layout.addLayout(self._build_chart_and_evaluation_row())
        self.content_layout.addLayout(self._build_checkpoints_and_resources_row())
        self.content_layout.addWidget(self._build_networks_card())
        self.content_layout.addWidget(self._build_rewards_card())
        self.content_layout.addWidget(self._build_events_card())
        self.content_layout.addStretch(1)

        self.scroll_area.setWidget(content)
        root.addWidget(self.scroll_area, 1)

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(3)
        title = QLabel("Dashboard")
        title.setObjectName("pageTitle")
        self.experiment_name_label = QLabel("No experiment loaded")
        self.experiment_name_label.setObjectName("experimentName")
        self.experiment_description_label = QLabel("")
        self.experiment_description_label.setObjectName("pageSubtitle")
        self.experiment_description_label.setWordWrap(True)
        self.experiment_description_label.setVisible(False)
        left.addWidget(title)
        left.addWidget(self.experiment_name_label)
        left.addWidget(self.experiment_description_label)
        header.addLayout(left, 1)

        right = QHBoxLayout()
        right.setSpacing(8)
        self.demo_badge = QLabel("DEMO DATA · simulated values")
        self.demo_badge.setObjectName("demoBadge")
        self.demo_badge.setVisible(False)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setObjectName("refreshButton")
        self.refresh_button.clicked.connect(lambda checked=False: self.refresh_requested.emit())
        right.addWidget(self.demo_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        right.addWidget(self.refresh_button, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addLayout(right)
        return header

    def _build_action_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("card")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 9, 14, 9)
        layout.setSpacing(8)

        controls_label = QLabel("Training controls")
        controls_label.setObjectName("sectionTitle")
        layout.addWidget(controls_label)

        self.action_start = QPushButton("Start")
        self.action_start.setObjectName("actionStart")
        self.action_start.setToolTip("Start training for the current configuration")
        self.action_pause = QPushButton("Pause")
        self.action_pause.setToolTip("Pause training at the next safe iteration boundary")
        self.action_resume = QPushButton("Resume")
        self.action_resume.setToolTip("Resume a paused training run")
        self.action_stop = QPushButton("Stop")
        self.action_stop.setObjectName("actionStop")
        self.action_stop.setToolTip("Stop training gracefully")
        self._action_buttons = {
            "start": self.action_start,
            "pause": self.action_pause,
            "resume": self.action_resume,
            "stop": self.action_stop,
        }
        for command, button in self._action_buttons.items():
            button.setEnabled(False)
            button.clicked.connect(lambda checked=False, cmd=command: self.command_requested.emit(cmd))
            layout.addWidget(button)

        layout.addStretch(1)

        self.open_viewer_button = QPushButton("Simulation Viewer")
        self.open_viewer_button.setToolTip("Open the independent simulation viewer")
        self.open_viewer_button.clicked.connect(lambda checked=False: self.open_viewer_requested.emit())
        self.open_logs_button = QPushButton("Latest Logs")
        self.open_logs_button.setToolTip("Open the latest training logs")
        self.open_logs_button.clicked.connect(lambda checked=False: self.open_logs_requested.emit())
        layout.addWidget(self.open_viewer_button)
        layout.addWidget(self.open_logs_button)
        return bar

    def _build_overview_card(self) -> QFrame:
        card, layout = _card(
            "Training overview",
            "Live metrics from the training process. Evaluation results are separated below.",
        )

        status_row = QHBoxLayout()
        status_caption = QLabel("Training status")
        status_caption.setObjectName("detailCaption")
        self.training_status_badge = StatusBadge("Idle", "neutral")
        status_row.addWidget(status_caption)
        status_row.addWidget(self.training_status_badge)
        status_row.addStretch(1)
        self.elapsed_label = QLabel("Elapsed: Unavailable")
        self.elapsed_label.setObjectName("detailValue")
        self.eta_label = QLabel("Estimated remaining: Unavailable")
        self.eta_label.setObjectName("detailValue")
        status_row.addWidget(self.elapsed_label)
        status_row.addSpacing(14)
        status_row.addWidget(self.eta_label)
        layout.addLayout(status_row)

        self.progress_label = QLabel("PPO iteration —")
        self.progress_label.setObjectName("detailValue")
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("trainingProgress")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(10)
        layout.addWidget(self.progress_label)
        layout.addWidget(self.progress_bar)

        self.iteration_card = MetricCard("PPO iteration")
        self.steps_card = MetricCard("Total environment steps")
        self.episodes_card = MetricCard("Episodes completed")
        self.throughput_card = MetricCard("Steps per second")
        self.environments_card = MetricCard("Parallel environments")
        self.reward_card = MetricCard("Average training reward")
        metric_cards = (
            self.iteration_card,
            self.steps_card,
            self.episodes_card,
            self.throughput_card,
            self.environments_card,
            self.reward_card,
        )
        metrics_grid = QGridLayout()
        metrics_grid.setHorizontalSpacing(10)
        metrics_grid.setVerticalSpacing(10)
        for index, metric_card in enumerate(metric_cards):
            metrics_grid.addWidget(metric_card, index // 3, index % 3)
            metrics_grid.setColumnStretch(index % 3, 1)
        layout.addLayout(metrics_grid)
        return card

    def _build_chart_and_evaluation_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(14)

        chart_card, chart_layout = _card(
            "Recent training reward trend",
            "Training metric: average episode reward per PPO update. This is not an evaluation score.",
        )
        self.reward_chart = TrendChart()
        chart_layout.addWidget(self.reward_chart)
        row.addWidget(chart_card, 3)

        evaluation_card, eval_layout = _card(
            "Evaluation metrics",
            "Separate from training metrics. Each evaluation is tied to a checkpoint and fixed evaluation settings.",
            chip=self._chip("evaluations"),
        )
        eval_layout.addWidget(_eyebrow("LATEST EVALUATION"))

        latest_row = QHBoxLayout()
        latest_row.setSpacing(12)
        self.latest_eval_win_rate_label = QLabel("—")
        self.latest_eval_win_rate_label.setObjectName("statValue")
        latest_text = QVBoxLayout()
        latest_text.setSpacing(2)
        self.latest_eval_games_label = QLabel("No evaluation results yet")
        self.latest_eval_games_label.setObjectName("statCaption")
        self.latest_eval_checkpoint_label = QLabel("")
        self.latest_eval_checkpoint_label.setObjectName("detailValue")
        self.latest_eval_checkpoint_label.setWordWrap(True)
        latest_text.addWidget(self.latest_eval_games_label)
        latest_text.addWidget(self.latest_eval_checkpoint_label)
        latest_row.addWidget(self.latest_eval_win_rate_label, 0, Qt.AlignmentFlag.AlignTop)
        latest_row.addLayout(latest_text, 1)
        eval_layout.addLayout(latest_row)

        self.latest_evaluation_grid = DetailGrid(
            {
                "goals": "Goals for / against",
                "reward": "Avg episode reward",
                "evaluated_at": "Evaluated at",
            }
        )
        eval_layout.addWidget(self.latest_evaluation_grid)
        eval_layout.addWidget(_divider())

        eval_layout.addWidget(_eyebrow("BEST EVALUATED CHECKPOINT"))
        self.best_evaluated_checkpoint_label = QLabel("No best checkpoint yet")
        self.best_evaluated_checkpoint_label.setObjectName("detailValue")
        self.best_evaluated_checkpoint_label.setWordWrap(True)
        self.best_evaluation_summary_label = QLabel("No evaluation results yet")
        self.best_evaluation_summary_label.setObjectName("statCaption")
        self.best_evaluation_summary_label.setWordWrap(True)
        eval_layout.addWidget(self.best_evaluated_checkpoint_label)
        eval_layout.addWidget(self.best_evaluation_summary_label)
        eval_layout.addStretch(1)
        row.addWidget(evaluation_card, 2)
        return row

    def _build_checkpoints_and_resources_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(14)

        checkpoint_card, checkpoint_layout = _card(
            "Checkpoints",
            "Latest saved checkpoint and the checkpoint currently marked as best evaluated.",
            chip=self._chip("checkpoints"),
        )
        checkpoint_layout.addWidget(_eyebrow("LATEST CHECKPOINT"))
        self.latest_checkpoint_grid = DetailGrid(
            {
                "checkpoint": "Checkpoint",
                "progress": "Progress",
                "saved_at": "Saved at",
                "architecture": "Architecture",
                "path": "Path",
                "state": "State",
            }
        )
        checkpoint_layout.addWidget(self.latest_checkpoint_grid)
        checkpoint_layout.addWidget(_divider())
        checkpoint_layout.addWidget(_eyebrow("BEST CHECKPOINT"))
        self.best_checkpoint_summary_label = QLabel("No checkpoint marked as best")
        self.best_checkpoint_summary_label.setObjectName("detailValue")
        self.best_checkpoint_summary_label.setWordWrap(True)
        self.best_checkpoint_notes_label = QLabel("")
        self.best_checkpoint_notes_label.setObjectName("detailCaption")
        self.best_checkpoint_notes_label.setWordWrap(True)
        checkpoint_layout.addWidget(self.best_checkpoint_summary_label)
        checkpoint_layout.addWidget(self.best_checkpoint_notes_label)
        checkpoint_layout.addStretch(1)
        row.addWidget(checkpoint_card, 1)

        resource_card, resource_layout = _card(
            "Processes & resources",
            "Observer usage is separate from training. Closing the observer does not stop training.",
            chip=self._chip("resources"),
        )

        training_row = QHBoxLayout()
        training_caption = QLabel("Training process")
        training_caption.setObjectName("detailValue")
        self.training_process_badge = StatusBadge("Unavailable", "warning")
        training_row.addWidget(training_caption)
        training_row.addStretch(1)
        training_row.addWidget(self.training_process_badge)
        self.training_process_detail_label = QLabel("—")
        self.training_process_detail_label.setObjectName("detailCaption")
        self.training_process_detail_label.setWordWrap(True)
        resource_layout.addLayout(training_row)
        resource_layout.addWidget(self.training_process_detail_label)

        observer_row = QHBoxLayout()
        observer_caption = QLabel("Observer process")
        observer_caption.setObjectName("detailValue")
        self.observer_process_badge = StatusBadge("Unavailable", "warning")
        observer_row.addWidget(observer_caption)
        observer_row.addStretch(1)
        observer_row.addWidget(self.observer_process_badge)
        self.observer_process_detail_label = QLabel("—")
        self.observer_process_detail_label.setObjectName("detailCaption")
        self.observer_process_detail_label.setWordWrap(True)
        resource_layout.addLayout(observer_row)
        resource_layout.addWidget(self.observer_process_detail_label)
        resource_layout.addWidget(_divider())
        resource_layout.addWidget(_eyebrow("RESOURCE USAGE"))

        self.cpu_bar = ResourceBar("CPU")
        self.ram_bar = ResourceBar("RAM")
        self.gpu_bar = ResourceBar("GPU")
        self.vram_bar = ResourceBar("VRAM")
        for bar in (self.cpu_bar, self.ram_bar, self.gpu_bar, self.vram_bar):
            resource_layout.addWidget(bar)
        resource_layout.addStretch(1)
        row.addWidget(resource_card, 1)
        return row

    def _build_networks_card(self) -> QFrame:
        card, layout = _card(
            "Active networks",
            "Discovered Actor and Critic implementations for the current experiment. "
            "Python modules remain the source of truth.",
            chip=self._chip("networks"),
        )
        networks_row = QHBoxLayout()
        networks_row.setSpacing(12)
        self.actor_network_card = NetworkCard("Actor")
        self.critic_network_card = NetworkCard("Critic")
        networks_row.addWidget(self.actor_network_card, 1)
        networks_row.addWidget(self.critic_network_card, 1)
        layout.addLayout(networks_row)
        return card

    def _build_rewards_card(self) -> QFrame:
        card, layout = _card(
            "Reward components",
            "Discovered reward functions. Contribution is the signed weighted average per episode; "
            "share is relative to the signed total of all enabled components.",
            chip=self._chip("rewards"),
        )
        self.reward_config_label = QLabel("Active configuration: —")
        self.reward_config_label.setObjectName("detailValue")
        layout.addWidget(self.reward_config_label)

        self.reward_table = QTableWidget(0, 6)
        self.reward_table.setHorizontalHeaderLabels(
            ["Component", "Category", "Weight", "Enabled", "Contribution", "Share"]
        )
        vertical_header = self.reward_table.verticalHeader()
        if vertical_header is not None:
            vertical_header.setVisible(False)
            vertical_header.setDefaultSectionSize(30)
        self.reward_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.reward_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.reward_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.reward_table.setAlternatingRowColors(True)
        header = self.reward_table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            for column in range(1, 6):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.reward_table)

        self.reward_empty_label = QLabel("No reward components discovered.")
        self.reward_empty_label.setObjectName("detailCaption")
        self.reward_empty_label.setVisible(False)
        layout.addWidget(self.reward_empty_label)

        self.dominant_reward_warning = QLabel("")
        self.dominant_reward_warning.setObjectName("warningBanner")
        self.dominant_reward_warning.setWordWrap(True)
        self.dominant_reward_warning.setVisible(False)
        layout.addWidget(self.dominant_reward_warning)
        return card

    def _build_events_card(self) -> QFrame:
        card, layout = _card(
            "Recent events",
            "Recent activity and errors from training, evaluation, observer, and GUI processes.",
            chip=self._chip("events"),
        )
        self.events_layout = QVBoxLayout()
        self.events_layout.setSpacing(6)
        layout.addLayout(self.events_layout)
        return card

    @property
    def demo_chips(self) -> dict[str, QLabel]:
        """The demo chips by section name, so tests can check what is marked."""
        return dict(self._chips)

    def _chip(self, section: str) -> QLabel:
        chip = QLabel("DEMO")
        chip.setObjectName("demoChip")
        chip.setToolTip("This panel shows demo values, not measurements from a live process")
        chip.setVisible(False)
        self._chips[section] = chip
        return chip

    def set_supported_commands(self, commands: frozenset[str]) -> None:
        """Tell the page which training commands the connected source can execute."""
        self._supported_commands = frozenset(commands)
        if self.snapshot is not None:
            self._update_controls(self.snapshot.training_status)

    def show_error(self, message: str) -> None:
        """Keep the failure visible for as long as the source stays broken."""
        reason = message.strip()
        if not reason.endswith((".", "!", "?")):
            reason += "."
        self.error_banner.setText(
            f"Dashboard data is stale: {reason} "
            "Training controls stay disabled until the source recovers."
        )
        self.error_banner.setVisible(True)

    def clear_error(self) -> None:
        if self.error_banner.isVisible():
            self.error_banner.setText("")
            self.error_banner.setVisible(False)

    def _update_demo_chips(self, snapshot: DashboardSnapshot) -> None:
        demo_sections = set(snapshot.demo_sections)
        for section, chip in self._chips.items():
            chip.setVisible(section in demo_sections)

    def update_snapshot(self, snapshot: DashboardSnapshot) -> None:
        changed = snapshot != self.snapshot
        self.snapshot = snapshot
        self.clear_error()
        self._update_controls(snapshot.training_status)
        if not changed:
            return
        self._update_header(snapshot)
        self._update_demo_chips(snapshot)
        self._update_overview(snapshot)
        self._update_reward_chart(snapshot)
        self._update_evaluation(snapshot)
        self._update_checkpoints(snapshot)
        self._update_processes_and_resources(snapshot)
        self._update_networks(snapshot)
        self._update_rewards(snapshot)
        self._update_events(snapshot)

    def _update_header(self, snapshot: DashboardSnapshot) -> None:
        self.experiment_name_label.setText(snapshot.experiment_name or "Unnamed experiment")
        description = snapshot.experiment_description.strip()
        self.experiment_description_label.setText(description)
        self.experiment_description_label.setVisible(bool(description))
        self.demo_badge.setVisible(snapshot.is_demo)

    def disable_controls(self) -> None:
        """Disable every training control, used while the data source is broken."""
        for button in self._action_buttons.values():
            button.setEnabled(False)

    def _update_controls(self, status: TrainingStatus) -> None:
        allowed = _ALLOWED_COMMANDS[status] & self._supported_commands
        for command, button in self._action_buttons.items():
            button.setEnabled(command in allowed)
            if command not in self._supported_commands:
                button.setToolTip(
                    f"{command.capitalize()} is not supported by the connected training source"
                )

    def _update_overview(self, snapshot: DashboardSnapshot) -> None:
        status = snapshot.training_status
        self.training_status_badge.set_status(status.value.capitalize(), _STATUS_TONES[status])

        if snapshot.target_iterations > 0:
            self.progress_bar.setRange(0, snapshot.target_iterations)
            self.progress_bar.setValue(max(0, min(snapshot.ppo_iteration, snapshot.target_iterations)))
            self.progress_label.setText(
                f"PPO iteration {snapshot.ppo_iteration:,} of {snapshot.target_iterations:,}"
            )
            target_subtitle = f"Target: {snapshot.target_iterations:,} PPO iterations"
        else:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
            self.progress_label.setText(f"PPO iteration {snapshot.ppo_iteration:,} (no target set)")
            target_subtitle = ""

        self.elapsed_label.setText(f"Elapsed: {format_duration(snapshot.elapsed_seconds)}")
        self.eta_label.setText(f"Estimated remaining: {format_duration(snapshot.eta_seconds)}")

        self.iteration_card.set_metric(f"{snapshot.ppo_iteration:,}", target_subtitle)
        self.steps_card.set_metric(f"{snapshot.total_environment_steps:,}", "Environment transitions collected")
        self.episodes_card.set_metric(f"{snapshot.total_episodes:,}", "Completed training episodes")
        self.throughput_card.set_metric(f"{snapshot.steps_per_second:,.1f}", "Environment steps per second")
        self.environments_card.set_metric(f"{snapshot.parallel_environments:,}", "Parallel RLGym environments")
        self.reward_card.set_metric(f"{snapshot.average_training_reward:.3f}", "Recent training average")

    def _update_reward_chart(self, snapshot: DashboardSnapshot) -> None:
        points = [(point.iteration, point.average_reward) for point in snapshot.reward_history]
        self.reward_chart.set_points(points)
        if points:
            self.reward_chart.setAccessibleDescription(
                f"{len(points)} points; latest {points[-1][1]:.3f} at PPO iteration {points[-1][0]:,}"
            )
        else:
            self.reward_chart.setAccessibleDescription("No reward history available")

    def _update_evaluation(self, snapshot: DashboardSnapshot) -> None:
        latest = snapshot.latest_evaluation
        if latest is None:
            _set_style_role(self.latest_eval_win_rate_label, "statValueEmpty")
            self.latest_eval_win_rate_label.setText("n/a")
            self.latest_eval_games_label.setText("No evaluation results yet")
            self.latest_eval_checkpoint_label.setText("")
            self.latest_evaluation_grid.set_values(
                {"goals": "Unavailable", "reward": "Unavailable", "evaluated_at": "Unavailable"}
            )
        else:
            _set_style_role(self.latest_eval_win_rate_label, "statValue")
            self.latest_eval_win_rate_label.setText(f"{latest.win_rate * 100:.1f}%")
            self.latest_eval_games_label.setText(f"Win rate over {latest.episodes} games")
            self.latest_eval_checkpoint_label.setText(f"Checkpoint: {latest.checkpoint_id}")
            self.latest_evaluation_grid.set_values(
                {
                    "goals": (
                        f"{latest.goals_for} / {latest.goals_against} "
                        f"({latest.goal_difference:+d})"
                    ),
                    "reward": f"{latest.average_reward:.3f}",
                    "evaluated_at": _format_datetime(latest.evaluated_at),
                }
            )

        best_evaluation = snapshot.best_evaluation
        if best_evaluation is None:
            self.best_evaluated_checkpoint_label.setText("No best checkpoint yet")
            self.best_evaluation_summary_label.setText("No evaluation results yet")
        else:
            self.best_evaluated_checkpoint_label.setText(
                f"Checkpoint {best_evaluation.checkpoint_id}"
            )
            self.best_evaluation_summary_label.setText(
                f"{best_evaluation.win_rate * 100:.1f}% win rate over {best_evaluation.episodes} games · "
                f"goals {best_evaluation.goals_for} / {best_evaluation.goals_against} "
                f"({best_evaluation.goal_difference:+d}) · "
                f"evaluated {_format_datetime(best_evaluation.evaluated_at)}"
            )

    def _update_checkpoints(self, snapshot: DashboardSnapshot) -> None:
        latest = snapshot.latest_checkpoint
        if latest is None:
            self.latest_checkpoint_grid.set_values(
                {
                    "checkpoint": "No checkpoints saved yet",
                    "progress": "Unavailable",
                    "saved_at": "Unavailable",
                    "architecture": "Unavailable",
                    "path": "Unavailable",
                    "state": "Unavailable",
                }
            )
        else:
            state = "Full resumable checkpoint" if latest.resumable else "Inference-only snapshot"
            if latest.is_best:
                state += " · marked best"
            self.latest_checkpoint_grid.set_values(
                {
                    "checkpoint": latest.identifier,
                    "progress": (
                        f"{latest.iteration:,} PPO iterations · "
                        f"{latest.environment_steps:,} environment steps"
                    ),
                    "saved_at": _format_datetime(latest.saved_at),
                    "architecture": latest.architecture,
                    "path": latest.path,
                    "state": f"{state} · {latest.file_size_mb:.1f} MB",
                }
            )

        best = snapshot.best_checkpoint
        if best is None:
            self.best_checkpoint_summary_label.setText("No checkpoint marked as best")
            self.best_checkpoint_notes_label.setText("")
        else:
            self.best_checkpoint_summary_label.setText(
                f"{best.identifier} · iteration {best.iteration:,} · best evaluated"
            )
            notes = [
                f"Path: {best.path}",
                f"Size: {best.file_size_mb:.1f} MB · "
                f"{'Full resumable' if best.resumable else 'Inference-only'}",
            ]
            if best.notes:
                notes.append(f"Notes: {best.notes}")
            self.best_checkpoint_notes_label.setText("\n".join(notes))

    def _update_processes_and_resources(self, snapshot: DashboardSnapshot) -> None:
        self._update_process(self.training_process_badge, self.training_process_detail_label, snapshot.training_process)
        self._update_process(self.observer_process_badge, self.observer_process_detail_label, snapshot.observer_process)

        resources = snapshot.resources
        self.cpu_bar.set_resource(resources.cpu_percent, f"{resources.cpu_percent:.1f}%")

        ram_percent = resources.ram_percent
        if ram_percent is None:
            self.ram_bar.set_resource(None, "Unavailable")
        else:
            self.ram_bar.set_resource(
                ram_percent,
                f"{resources.ram_used_gb:.1f} / {resources.ram_total_gb:.1f} GiB ({ram_percent:.0f}%)",
            )

        if resources.gpu_percent is None:
            self.gpu_bar.set_resource(None, "Unavailable")
        else:
            self.gpu_bar.set_resource(resources.gpu_percent, f"{resources.gpu_percent:.1f}%")

        vram_percent = resources.vram_percent
        if vram_percent is None:
            self.vram_bar.set_resource(None, "Unavailable")
        else:
            self.vram_bar.set_resource(
                vram_percent,
                f"{resources.vram_used_gb:.1f} / {resources.vram_total_gb:.1f} GiB ({vram_percent:.0f}%)",
            )

    def _update_process(self, badge: StatusBadge, detail_label: QLabel, info: ProcessInfo) -> None:
        text, tone = _PROCESS_TONES[info.state]
        badge.set_status(text, tone)
        detail = info.detail.strip()
        if info.pid is not None:
            detail = f"PID {info.pid} · {detail}" if detail else f"PID {info.pid}"
        detail_label.setText(detail or "No process details available")

    def _update_networks(self, snapshot: DashboardSnapshot) -> None:
        by_role = {network.role.lower(): network for network in snapshot.networks}
        self.actor_network_card.set_network(by_role.get("actor"))
        self.critic_network_card.set_network(by_role.get("critic"))

    def _update_rewards(self, snapshot: DashboardSnapshot) -> None:
        self.reward_config_label.setText(
            f"Active configuration: {snapshot.reward_configuration or 'Unavailable'}"
        )
        rewards = snapshot.rewards
        rows = share_rows(rewards)

        cache_key = (snapshot.reward_configuration, rewards)
        if cache_key != self._rewards_cache:
            self._rewards_cache = cache_key
            self.reward_table.setRowCount(len(rewards))
            self.reward_empty_label.setVisible(not rewards)
            for row, (reward, share) in enumerate(zip(rewards, rows, strict=True)):
                if share is None:
                    contribution_text = "\u2014"
                    share_text = "\u2014"
                else:
                    contribution_text = f"{reward.contribution:+.3f}"
                    share_text = share.percent_text

                values = [
                    reward.name,
                    reward.category,
                    f"{reward.weight:g}",
                    "Yes" if reward.enabled else "No",
                    contribution_text,
                    share_text,
                ]
                for column, text in enumerate(values):
                    item = QTableWidgetItem(text)
                    if column >= 2:
                        item.setTextAlignment(
                            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                        )
                    if not reward.enabled:
                        item.setForeground(QColor(COLORS["muted"]))
                    if column == 0 and reward.description:
                        item.setToolTip(reward.description)
                    self.reward_table.setItem(row, column, item)

            row_height = 30
            table_height = 38 + max(1, len(rewards)) * row_height + 4
            self.reward_table.setFixedHeight(min(table_height, 340))

        dominant = dominant_reward_share(rewards)
        if dominant is not None:
            self.dominant_reward_warning.setText(
                f"Reward warning: {dominant.component.name} accounts for {dominant.percent_text} "
                "of the signed total reward across enabled components. "
                "One component dominates the reward signal; review the weights."
            )
            self.dominant_reward_warning.setVisible(True)
        else:
            self.dominant_reward_warning.setText("")
            self.dominant_reward_warning.setVisible(False)

    def _update_events(self, snapshot: DashboardSnapshot) -> None:
        events = snapshot.recent_events
        if events == self._events_cache:
            return
        self._events_cache = events

        while self.events_layout.count():
            item = self.events_layout.takeAt(0)
            if item is None:
                break
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

        if not events:
            empty = QLabel("No events recorded.")
            empty.setObjectName("detailCaption")
            self.events_layout.addWidget(empty)
            return

        severity_tones = {
            Severity.INFO: "info",
            Severity.WARNING: "warning",
            Severity.ERROR: "danger",
        }
        for event in events:
            row_frame = QFrame()
            row_frame.setObjectName("eventRow")
            row_layout = QHBoxLayout(row_frame)
            row_layout.setContentsMargins(10, 7, 10, 7)
            row_layout.setSpacing(10)

            time_label = QLabel(event.timestamp.strftime("%Y-%m-%d %H:%M:%S"))
            time_label.setObjectName("eventTime")
            time_label.setMinimumWidth(126)
            severity_badge = StatusBadge(event.severity.value.capitalize(), severity_tones[event.severity])
            source_label = QLabel(event.source)
            source_label.setObjectName("eventSource")
            source_label.setMinimumWidth(78)
            message_label = QLabel(event.message)
            message_label.setObjectName("eventMessage")
            message_label.setTextFormat(Qt.TextFormat.PlainText)
            message_label.setWordWrap(True)
            message_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

            row_layout.addWidget(time_label, 0, Qt.AlignmentFlag.AlignTop)
            row_layout.addWidget(severity_badge, 0, Qt.AlignmentFlag.AlignTop)
            row_layout.addWidget(source_label, 0, Qt.AlignmentFlag.AlignTop)
            row_layout.addWidget(message_label, 1)
            if event.is_demo:
                demo_chip = QLabel("DEMO")
                demo_chip.setObjectName("demoChip")
                row_layout.addWidget(demo_chip, 0, Qt.AlignmentFlag.AlignTop)
            self.events_layout.addWidget(row_frame)
