"""The Simulation Viewer page.

The page is passive: main pushes a :class:`ViewerStatus` in, and the page emits
requests for the observer. It never touches a process, so it can show every state
honestly - no experiment open, no published checkpoint, RLViser missing, running,
failed - without pretending to know more than it was told.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from rocket_league_ai.gui.widgets.common import DetailGrid, MetricCard, StatusBadge
from rocket_league_ai.integrations.rlviser import DOWNLOAD_COMMAND
from rocket_league_ai.observer.models import (
    ObserverState,
    ObserverStatus,
    ViewerAvailability,
    ViewerStatus,
)

_AVAILABILITY = {
    ViewerAvailability.NO_EXPERIMENT: ("No experiment", "warning"),
    ViewerAvailability.IDLE: ("Idle", "neutral"),
    ViewerAvailability.RUNNING: ("Running", "good"),
    ViewerAvailability.FAILED: ("Failed", "danger"),
}

_VIEWER_STATES = {
    "not_launched": ("Not started", "neutral"),
    "running": ("Running", "good"),
    "missing_binary": ("Binary missing", "warning"),
    "unavailable": ("Unavailable", "warning"),
    "failed": ("Failed", "danger"),
}

_VIEWER_HELP = {
    "not_launched": "RLViser starts with the observer.",
    "running": "RLViser is drawing the observer's simulation.",
    "missing_binary": "RLViser is not installed, so there is no window to watch.",
    "unavailable": "rlviser_py is not installed, so the viewer cannot be driven.",
    "failed": "RLViser reported an error; the details below say what happened.",
}


def _card(title: str, subtitle: str = "") -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)
    title_label = QLabel(title)
    title_label.setObjectName("sectionTitle")
    layout.addWidget(title_label)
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


class ViewerPage(QWidget):
    """Watches a published snapshot play, without touching training."""

    start_requested = pyqtSignal()
    stop_requested = pyqtSignal()
    speed_changed = pyqtSignal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # The page paints its own background and takes the same title styling as the
        # pages built on PageScaffold; without this name the title renders in the
        # default grey on a light page and is barely readable.
        self.setObjectName("pageRoot")
        self.status: ViewerStatus | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 14)
        root.setSpacing(12)

        self.error_banner = QLabel("")
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.setVisible(False)
        root.addWidget(self.error_banner)

        root.addLayout(self._build_header())

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        content.setObjectName("dashboardContent")
        self.content_layout = QVBoxLayout(content)
        self.content_layout.setContentsMargins(0, 0, 6, 6)
        self.content_layout.setSpacing(14)
        self.content_layout.addWidget(self._build_status_card())
        self.content_layout.addWidget(self._build_controls_card())
        self.content_layout.addWidget(self._build_rlviser_card())
        self.content_layout.addWidget(self._build_explanation_card())
        self.content_layout.addStretch(1)

        self.scroll_area.setWidget(content)
        root.addWidget(self.scroll_area, 1)

        self.update_status(
            ViewerStatus(
                availability=ViewerAvailability.NO_EXPERIMENT,
                message="Waiting for the viewer to report.",
            )
        )

    # -- construction -----------------------------------------------------------
    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(3)
        title = QLabel("Simulation Viewer / RLViser")
        title.setObjectName("pageTitle")
        self.experiment_label = QLabel("No experiment open")
        self.experiment_label.setObjectName("experimentName")
        self.message_label = QLabel("")
        self.message_label.setObjectName("pageSubtitle")
        self.message_label.setWordWrap(True)
        left.addWidget(title)
        left.addWidget(self.experiment_label)
        left.addWidget(self.message_label)
        header.addLayout(left, 1)

        self.availability_badge = StatusBadge("No experiment", "warning")
        header.addWidget(self.availability_badge, 0, Qt.AlignmentFlag.AlignTop)
        return header

    def _build_status_card(self) -> QFrame:
        card, layout = _card(
            "Observer",
            "A separate process with its own RocketSim environment. It reads published snapshots and never "
            "writes weights or touches training.",
        )
        self.details = DetailGrid(
            {
                "checkpoint": "Checkpoint",
                "iteration": "Checkpoint iteration",
                "steps": "Simulation steps",
                "episodes": "Episodes",
                "rate": "Measured steps/s",
                "target": "Target steps/s",
            },
            caption_width=140,
        )
        layout.addWidget(self.details)
        return card

    def _build_controls_card(self) -> QFrame:
        card, layout = _card(
            "Playback",
            "Playback speed changes the observer's own cadence only. Training keeps running exactly as it was.",
        )
        row = QHBoxLayout()
        row.setSpacing(10)
        speed_label = QLabel("Playback speed")
        speed_label.setObjectName("detailCaption")
        self.speed_input = QDoubleSpinBox()
        self.speed_input.setObjectName("playbackSpeed")
        self.speed_input.setRange(0.1, 10.0)
        self.speed_input.setSingleStep(0.25)
        self.speed_input.setDecimals(2)
        self.speed_input.setValue(1.0)
        self.speed_input.setSuffix("x")
        self.speed_input.valueChanged.connect(self._on_speed_changed)
        self.reset_speed_button = QPushButton("1x")
        self.reset_speed_button.setToolTip("Back to real-time playback")
        self.reset_speed_button.clicked.connect(lambda checked=False: self.speed_input.setValue(1.0))
        row.addWidget(speed_label)
        row.addWidget(self.speed_input)
        row.addWidget(self.reset_speed_button)
        row.addStretch(1)

        self.start_button = QPushButton("Start observer")
        self.start_button.setObjectName("actionStart")
        self.start_button.setToolTip("Play the newest published checkpoint in a separate process")
        self.start_button.clicked.connect(lambda checked=False: self.start_requested.emit())
        self.stop_button = QPushButton("Stop observer")
        self.stop_button.setObjectName("actionStop")
        self.stop_button.setToolTip("Close the observer and its viewer; training is not affected")
        self.stop_button.clicked.connect(lambda checked=False: self.stop_requested.emit())
        row.addWidget(self.start_button)
        row.addWidget(self.stop_button)
        layout.addLayout(row)

        metrics = QHBoxLayout()
        metrics.setSpacing(10)
        self.speed_card = MetricCard("Playback speed")
        self.rate_card = MetricCard("Measured steps/s")
        self.steps_card = MetricCard("Simulation steps")
        for card_widget in (self.speed_card, self.rate_card, self.steps_card):
            metrics.addWidget(card_widget)
        layout.addLayout(metrics)
        return card

    def _build_rlviser_card(self) -> QFrame:
        card, layout = _card(
            "RLViser",
            "The window that draws the simulation. The observer finds the binary, starts it and reports what "
            "it finds instead of failing silently.",
        )
        row = QHBoxLayout()
        caption = QLabel("Viewer")
        caption.setObjectName("detailValue")
        self.viewer_badge = StatusBadge("Not started", "neutral")
        row.addWidget(caption)
        row.addStretch(1)
        row.addWidget(self.viewer_badge)
        layout.addLayout(row)

        self.viewer_detail_label = QLabel("")
        self.viewer_detail_label.setObjectName("detailCaption")
        self.viewer_detail_label.setWordWrap(True)
        self.viewer_detail_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.viewer_detail_label)

        self.binary_label = QLabel("")
        self.binary_label.setObjectName("detailValue")
        self.binary_label.setWordWrap(True)
        self.binary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.binary_label)

        self.install_hint_label = QLabel("")
        self.install_hint_label.setObjectName("warningBanner")
        self.install_hint_label.setWordWrap(True)
        self.install_hint_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.install_hint_label.setVisible(False)
        layout.addWidget(self.install_hint_label)
        return card

    def _build_explanation_card(self) -> QFrame:
        card, layout = _card("How this works")
        layout.addWidget(_eyebrow("SEPARATION FROM TRAINING"))
        for line in (
            "The observer runs in its own process with its own RocketSim environment, so closing or killing "
            "it cannot stop, slow down or change training.",
            "It reads the newest published checkpoint (checkpoints/LATEST) and only the inference snapshot, "
            "never the resumable training state.",
            "Playback speed sets how many simulation steps the observer performs per second. It is not part "
            "of the training configuration and is never written to it.",
        ):
            label = QLabel(f"• {line}")
            label.setObjectName("detailValue")
            label.setWordWrap(True)
            layout.addWidget(label)
        return card

    # -- input ------------------------------------------------------------------
    def set_speed(self, speed: float) -> None:
        """Show the speed the observer is using, without emitting a request."""
        blocked = self.speed_input.blockSignals(True)
        self.speed_input.setValue(float(speed))
        self.speed_input.blockSignals(blocked)

    def _on_speed_changed(self, value: float) -> None:
        self.speed_changed.emit(float(value))

    def show_error(self, message: str) -> None:
        reason = message.strip()
        if not reason.endswith((".", "!", "?")):
            reason += "."
        self.error_banner.setText(f"The viewer could not refresh: {reason}")
        self.error_banner.setVisible(True)

    def clear_error(self) -> None:
        if self.error_banner.isVisible():
            self.error_banner.setText("")
            self.error_banner.setVisible(False)

    def update_status(self, status: ViewerStatus) -> None:
        self.status = status
        self.clear_error()
        self._update_header(status)
        self._update_observer(status.observer)
        self._update_viewer(status)
        self._update_controls(status)

    def _update_header(self, status: ViewerStatus) -> None:
        text, tone = _AVAILABILITY[status.availability]
        self.availability_badge.set_status(text, tone)
        self.experiment_label.setText(status.experiment or "No experiment open")
        self.message_label.setText(status.message)

    def _update_observer(self, observer: ObserverStatus | None) -> None:
        if observer is None or observer.checkpoint_id is None:
            self.details.set_values(
                {
                    "checkpoint": "No checkpoint watched yet",
                    "iteration": "—",
                    "steps": "—",
                    "episodes": "—",
                    "rate": "—",
                    "target": "—",
                }
            )
            self.speed_card.set_metric("—", "Not running")
            self.rate_card.set_metric("—", "Not running")
            self.steps_card.set_metric("—", "Not running")
            return
        self.details.set_values(
            {
                "checkpoint": observer.checkpoint_id,
                "iteration": f"{observer.checkpoint_iteration:,}" if observer.checkpoint_iteration is not None else "—",
                "steps": f"{observer.environment_steps:,}",
                "episodes": f"{observer.episodes:,}",
                "rate": f"{observer.steps_per_second:.1f}",
                "target": f"{observer.target_steps_per_second:.1f}",
            }
        )
        self.speed_card.set_metric(
            f"{observer.playback_speed:g}x",
            f"Target {observer.target_steps_per_second:.1f} steps/s",
        )
        self.rate_card.set_metric(f"{observer.steps_per_second:.1f}", "Measured over the last steps")
        self.steps_card.set_metric(f"{observer.environment_steps:,}", f"{observer.episodes:,} episodes played")

    def _update_viewer(self, status: ViewerStatus) -> None:
        observer = status.observer
        state = observer.viewer_state if observer is not None else "not_launched"
        text, tone = _VIEWER_STATES.get(state, (state, "neutral"))
        self.viewer_badge.set_status(text, tone)
        detail = (observer.viewer_detail if observer is not None else "") or _VIEWER_HELP.get(state, "")
        self.viewer_detail_label.setText(detail)
        self.binary_label.setText(f"Binary: {status.rlviser_binary}" if status.rlviser_binary else "Binary: not found")
        hint = status.rlviser_hint or (DOWNLOAD_COMMAND if state in {"missing_binary", "unavailable"} else "")
        self.install_hint_label.setText(hint)
        self.install_hint_label.setVisible(bool(hint))

    def _update_controls(self, status: ViewerStatus) -> None:
        observer = status.observer
        running = observer is not None and observer.state is ObserverState.RUNNING
        # A failure must stay recoverable: Start is the way back from FAILED, so it
        # is only disabled while the observer is actually running.
        self.start_button.setEnabled(
            status.availability in (ViewerAvailability.IDLE, ViewerAvailability.FAILED) and not running
        )
        self.stop_button.setEnabled(running)
        # Only mirror the speed while it is the observer's real speed; otherwise a
        # value the user just typed would be overwritten on the next poll.
        if observer is not None and running:
            self.set_speed(observer.playback_speed)
        if status.availability is ViewerAvailability.NO_EXPERIMENT:
            self.start_button.setToolTip("Open an experiment first (--experiment PATH)")
        elif status.latest_checkpoint is None:
            self.start_button.setToolTip("No checkpoint has been published yet")
        else:
            self.start_button.setToolTip("Play the newest published checkpoint in a separate process")
