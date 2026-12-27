from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import cast

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from rocket_league_ai.communication.protocol import Command
from rocket_league_ai.dashboard.fake_data import FakeDashboardSource
from rocket_league_ai.dashboard.models import DashboardDataSource, SourceNotReady
from rocket_league_ai.gui.pages.analytics import AnalyticsPage
from rocket_league_ai.gui.pages.checkpoints import CheckpointsPage
from rocket_league_ai.gui.pages.configuration import ConfigurationPage
from rocket_league_ai.gui.pages.dashboard import DashboardPage
from rocket_league_ai.gui.pages.evaluation import EvaluationPage
from rocket_league_ai.gui.pages.experiments import ExperimentsPage
from rocket_league_ai.gui.pages.logs import LogsPage
from rocket_league_ai.gui.pages.models import ModelsPage
from rocket_league_ai.gui.pages.rewards import RewardsPage
from rocket_league_ai.gui.pages.training import TrainingPage
from rocket_league_ai.gui.services import ExperimentRepository, LogService
from rocket_league_ai.gui.styles.theme import STYLESHEET
from rocket_league_ai.gui.widgets.common import StatusBadge
from rocket_league_ai.training.process_source import WorkerProcessSource

ALL_COMMANDS = frozenset({"start", "pause", "resume", "stop"})

PAGE_NAMES = (
    "Dashboard",
    "Training",
    "Rewards",
    "Models / Networks",
    "Checkpoints",
    "Analytics",
    "Simulation Viewer / RLViser",
    "Evaluation",
    "Play vs AI / RLBot",
    "Experiments",
    "Configuration",
    "Logs and Diagnostics",
)


class MainWindow(QMainWindow):
    def __init__(
        self,
        data_source: DashboardDataSource | None = None,
        experiments_root: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.data_source: DashboardDataSource = (
            data_source if data_source is not None else WorkerProcessSource()
        )
        self.experiments_root = Path(experiments_root) if experiments_root is not None else Path("experiments")
        self.last_refresh_error: Exception | None = None
        self.nav_buttons: dict[str, QPushButton] = {}
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(150)
        self._poll_timer.timeout.connect(lambda: self.refresh_dashboard(quiet=True))

        self.setWindowTitle("Rocket League AI — Training Control Center")
        self.setMinimumSize(1024, 700)
        self.resize(1440, 900)

        root = QWidget()
        root.setObjectName("rootWindow")
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_sidebar())

        self.pages_stack = QStackedWidget()
        self.dashboard = DashboardPage()
        self.dashboard.set_supported_commands(self._supported_commands())
        self.dashboard.command_requested.connect(self._on_command_requested)
        self.dashboard.refresh_requested.connect(self.refresh_dashboard)
        self.dashboard.open_viewer_requested.connect(
            lambda: self.show_page("Simulation Viewer / RLViser")
        )
        self.dashboard.open_logs_requested.connect(lambda: self.show_page("Logs and Diagnostics"))
        self.pages_stack.addWidget(self.dashboard)

        repository = ExperimentRepository(self.experiments_root)
        self.configuration_page = ConfigurationPage(repository)
        self.experiments_page = ExperimentsPage(repository)
        self.logs_page = LogsPage(LogService(self.experiments_root))
        self.models_page = ModelsPage(repository)
        self.rewards_page = RewardsPage(repository)
        self.training_page = TrainingPage(repository, self.data_source)
        self.analytics_page = AnalyticsPage(repository)
        self.checkpoints_page = CheckpointsPage(repository)
        self.evaluation_page = EvaluationPage(repository)
        implemented: dict[str, QWidget] = {
            "Training": self.training_page,
            "Analytics": self.analytics_page,
            "Checkpoints": self.checkpoints_page,
            "Evaluation": self.evaluation_page,
            "Rewards": self.rewards_page,
            "Models / Networks": self.models_page,
            "Experiments": self.experiments_page,
            "Configuration": self.configuration_page,
            "Logs and Diagnostics": self.logs_page,
        }

        self.placeholder_pages: dict[str, QWidget] = {}
        for name in PAGE_NAMES[1:]:
            page = implemented.get(name)
            if page is None:
                page = self._build_placeholder_page(name)
                self.placeholder_pages[name] = page
            self.pages_stack.addWidget(page)

        root_layout.addWidget(self.pages_stack, 1)
        self.setCentralWidget(root)

        self.show_page("Dashboard")
        self.refresh_dashboard()
        if getattr(self.data_source, "live_updates", False):
            self._poll_timer.start()

    def _supported_commands(self) -> frozenset[str]:
        commands = getattr(self.data_source, "supported_commands", ALL_COMMANDS)
        return frozenset(commands)

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(236)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 18, 14, 14)
        layout.setSpacing(6)

        title = QLabel("Rocket League AI")
        title.setObjectName("appTitle")
        subtitle = QLabel("Training Control Center")
        subtitle.setObjectName("appSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(12)

        section_label = QLabel("WORKSPACE")
        section_label.setObjectName("navSection")
        layout.addWidget(section_label)

        button_group = QButtonGroup(self)
        button_group.setExclusive(True)
        for name in PAGE_NAMES:
            button = QPushButton(name)
            button.setObjectName("navButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked=False, page_name=name: self.show_page(page_name))
            button_group.addButton(button)
            self.nav_buttons[name] = button
            layout.addWidget(button)

        layout.addStretch(1)
        footer = QLabel(
            "Milestone 3 · Training, Rewards, Models, Checkpoints, Analytics,\n"
            "Evaluation, Experiments, Configuration, Logs"
        )
        footer.setObjectName("sidebarFooter")
        footer.setWordWrap(True)
        layout.addWidget(footer)
        return sidebar

    def _build_placeholder_page(self, name: str) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(12)

        title = QLabel(name)
        title.setObjectName("pageTitle")
        badge = StatusBadge("Not implemented in this milestone", "warning")
        description = QLabel(
            "This page is not implemented in this milestone. "
            "It is reserved for a later phase and shows no fake functionality."
        )
        description.setObjectName("pageSubtitle")
        description.setWordWrap(True)
        description.setMaximumWidth(560)

        layout.addWidget(title)
        layout.addWidget(badge, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(description)
        layout.addStretch(1)
        return page

    def show_page(self, page_name: str) -> None:
        if page_name not in PAGE_NAMES:
            raise ValueError(f"Unknown page: {page_name}")
        self.pages_stack.setCurrentIndex(PAGE_NAMES.index(page_name))
        self.nav_buttons[page_name].setChecked(True)

    @property
    def current_page_name(self) -> str:
        return PAGE_NAMES[self.pages_stack.currentIndex()]

    def _show_status(self, message: str, timeout_ms: int) -> None:
        bar = self.statusBar()
        if bar is not None:
            bar.showMessage(message, timeout_ms)

    def refresh_dashboard(self, *, quiet: bool = False) -> None:
        try:
            snapshot = self.data_source.snapshot()
        except SourceNotReady:  # a worker that has not spoken yet is not a failure
            self.dashboard.disable_controls()
            if not quiet:
                self._show_status("Waiting for the training worker to report.", 4000)
            return
        except Exception as exc:  # keep the GUI alive and surface the failure
            self.last_refresh_error = exc
            self.dashboard.show_error(str(exc))
            self.dashboard.disable_controls()
            self._show_status(f"Dashboard refresh failed: {exc}", 10000)
            return
        recovered = self.last_refresh_error is not None
        self.last_refresh_error = None
        self.dashboard.update_snapshot(snapshot)
        if not quiet or recovered:
            suffix = " · demo data (fake values)" if snapshot.is_demo else ""
            self._show_status(f"Dashboard updated{suffix}", 4000)

    def _on_command_requested(self, command: str) -> None:
        labels = {"start": "Start", "pause": "Pause", "resume": "Resume", "stop": "Stop"}
        label = labels.get(command, command)
        supported = self._supported_commands()
        if command not in supported:
            self._show_status(
                f"{label} is not available: the connected training source only supports "
                f"{_join_commands(supported)}.",
                6000,
            )
            return
        send_command = getattr(self.data_source, "send_command", None)
        if not callable(send_command):
            self._show_status(
                f"{label} requested. Training controls are not connected to a training process "
                "in this milestone.",
                6000,
            )
            return
        try:
            send_command(Command(command))
        except Exception as exc:
            self.last_refresh_error = exc
            self.dashboard.show_error(str(exc))
            self.dashboard.disable_controls()
            self._show_status(f"{label} failed: {exc}", 10000)
            return
        self._show_status(f"{label} command sent to the training worker.", 6000)

    def closeEvent(self, event: QCloseEvent | None) -> None:
        self._poll_timer.stop()
        close = getattr(self.data_source, "close", None)
        if callable(close):
            close()
        super().closeEvent(event)


def _join_commands(commands: frozenset[str]) -> str:
    names = sorted(command.capitalize() for command in commands)
    if not names:
        return "no commands"
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])} and {names[-1]}"


def create_app(argv: list[str] | None = None) -> QApplication:
    app = QApplication.instance()
    if app is None:  # noqa: SIM108 - an explicit branch reads better than a cast ternary
        app = QApplication(sys.argv if argv is None else argv)
    else:
        app = cast(QApplication, app)
    app.setApplicationName("Rocket League AI")
    app.setOrganizationName("Rocket League AI")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rocket League AI training control center")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="show the static fake demo snapshot without starting a training worker",
    )
    parser.add_argument(
        "--experiments-root",
        default="experiments",
        help="directory the configuration, experiment and log pages read from",
    )
    args = parser.parse_args(argv)
    app = create_app([sys.argv[0]])
    window = MainWindow(
        data_source=FakeDashboardSource() if args.demo else None,
        experiments_root=args.experiments_root,
    )
    window.show()
    return app.exec()
