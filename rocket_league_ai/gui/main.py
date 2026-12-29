from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, cast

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
from rocket_league_ai.gui.on_demand import OnDemandTrainingSource
from rocket_league_ai.gui.pages.analytics import AnalyticsPage
from rocket_league_ai.gui.pages.checkpoints import CheckpointsPage
from rocket_league_ai.gui.pages.configuration import ConfigurationPage
from rocket_league_ai.gui.pages.dashboard import DashboardPage
from rocket_league_ai.gui.pages.evaluation import EvaluationPage
from rocket_league_ai.gui.pages.experiments import ExperimentsPage
from rocket_league_ai.gui.pages.logs import LogsPage
from rocket_league_ai.gui.pages.models import ModelsPage
from rocket_league_ai.gui.pages.packs import PacksPage
from rocket_league_ai.gui.pages.rewards import RewardsPage
from rocket_league_ai.gui.pages.rlbot import RLBotPage
from rocket_league_ai.gui.pages.training import TrainingPage
from rocket_league_ai.gui.pages.viewer import ViewerPage
from rocket_league_ai.gui.services import ExperimentRepository, LogService
from rocket_league_ai.gui.styles.theme import STYLESHEET
from rocket_league_ai.gui.widgets.common import StatusBadge
from rocket_league_ai.observer.service import ObserverProcessService

ALL_COMMANDS = frozenset({"start", "pause", "resume", "stop"})
VIEWER_PAGE = "Simulation Viewer / RLViser"

#: Sidebar labels for pages whose full name does not fit the sidebar at the minimum
#: window width. The full name stays the page key everywhere else.
NAV_LABELS = {
    "Simulation Viewer / RLViser": "Simulation Viewer",
}

PAGE_NAMES = (
    "Dashboard",
    "Training",
    "Training Packs",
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
        observer_service: ObserverProcessService | None = None,
    ) -> None:
        super().__init__()
        self.experiments_root = Path(experiments_root) if experiments_root is not None else Path("experiments")
        self.repository = ExperimentRepository(self.experiments_root)
        self.selected_experiment: str | None = None
        self.data_source: DashboardDataSource = (
            data_source
            if data_source is not None
            else OnDemandTrainingSource(self._start_selected_experiment)
        )
        # An observer service given to the window keeps whatever experiment it was built
        # with; one built here follows the experiment selected in the window.
        self._observer_follows_selection = observer_service is None
        self.observer_service = observer_service if observer_service is not None else ObserverProcessService()
        self.last_refresh_error: Exception | None = None
        self.nav_buttons: dict[str, QPushButton] = {}
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(150)
        self._poll_timer.timeout.connect(self._poll)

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

        repository = self.repository
        self.configuration_page = ConfigurationPage(repository)
        self.experiments_page = ExperimentsPage(repository)
        self.logs_page = LogsPage(LogService(self.experiments_root))
        self.models_page = ModelsPage(repository)
        self.rewards_page = RewardsPage(repository)
        self.packs_page = PacksPage()
        self.training_page = TrainingPage(repository, self.data_source)
        self.training_page.selector.selection_changed.connect(self._select_experiment)
        # The selector already shows an experiment, so that is the one Start trains.
        preselected = self.training_page.selector.current_entry
        self.selected_experiment = preselected.name if preselected is not None else None
        if self._observer_follows_selection and self.selected_experiment:
            # The viewer watches the experiment the window already has selected.
            self.observer_service.set_experiment_root(
                self.experiments_root / self.selected_experiment
            )
        self.analytics_page = AnalyticsPage(repository)
        self.checkpoints_page = CheckpointsPage(repository)
        self.evaluation_page = EvaluationPage(repository)
        self.rlbot_page = RLBotPage(repository)
        implemented: dict[str, QWidget] = {
            "Training": self.training_page,
            "Analytics": self.analytics_page,
            "Checkpoints": self.checkpoints_page,
            "Evaluation": self.evaluation_page,
            "Rewards": self.rewards_page,
            "Training Packs": self.packs_page,
            "Models / Networks": self.models_page,
            "Experiments": self.experiments_page,
            "Configuration": self.configuration_page,
            "Play vs AI / RLBot": self.rlbot_page,
            "Logs and Diagnostics": self.logs_page,
        }

        self.viewer = ViewerPage()
        self.viewer.start_requested.connect(self._on_observer_start)
        self.viewer.stop_requested.connect(self._on_observer_stop)
        self.viewer.speed_changed.connect(self._on_observer_speed)

        # The stack is built in PAGE_NAMES order, so a page's stack index is its
        # nav index; the viewer page replaces its placeholder in place.
        self.placeholder_pages: dict[str, QWidget] = {}
        for name in PAGE_NAMES[1:]:
            if name == VIEWER_PAGE:
                self.pages_stack.addWidget(self.viewer)
                continue
            page = implemented.get(name)
            if page is None:
                page = self._build_placeholder_page(name)
                self.placeholder_pages[name] = page
            self.pages_stack.addWidget(page)

        root_layout.addWidget(self.pages_stack, 1)
        self.setCentralWidget(root)

        self.show_page("Dashboard")
        self.refresh_dashboard()
        self.refresh_viewer(quiet=True)
        if getattr(self.data_source, "live_updates", False) or getattr(
            self.observer_service, "live_updates", False
        ):
            self._poll_timer.start()

    def _poll(self) -> None:
        self.refresh_dashboard(quiet=True)
        self.refresh_viewer(quiet=True)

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
            button = QPushButton(NAV_LABELS.get(name, name))
            button.setToolTip(name)
            button.setObjectName("navButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked=False, page_name=name: self.show_page(page_name))
            button_group.addButton(button)
            self.nav_buttons[name] = button
            layout.addWidget(button)

        layout.addStretch(1)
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

    def refresh_viewer(self, *, quiet: bool = False) -> None:
        try:
            status = self.observer_service.status()
        except Exception as exc:  # keep the page alive and say what broke
            self.viewer.show_error(str(exc))
            return
        self.viewer.update_status(status)
        if not quiet:
            self._show_status(status.message or "Viewer updated", 6000)

    def _on_observer_start(self) -> None:
        try:
            self.observer_service.start()
        except Exception as exc:
            self.viewer.show_error(str(exc))
            self._show_status(f"The observer could not start: {exc}", 10000)
            return
        self._show_status("Observer starting.", 6000)
        self.refresh_viewer(quiet=True)

    def _on_observer_stop(self) -> None:
        try:
            self.observer_service.stop()
        except Exception as exc:
            self.viewer.show_error(str(exc))
            self._show_status(f"The observer could not be stopped: {exc}", 10000)
            return
        self._show_status("Observer stopping.", 6000)
        self.refresh_viewer(quiet=True)

    def _on_observer_speed(self, speed: float) -> None:
        try:
            self.observer_service.set_speed(speed)
        except Exception as exc:
            self.viewer.show_error(str(exc))
            self._show_status(f"The playback speed was not applied: {exc}", 10000)
            return
        self._show_status(f"Observer playback speed set to {speed:g}x.", 4000)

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

    def _select_experiment(self, name: str) -> None:
        """Remember which experiment the Start control would train, and what the viewer watches."""
        self.selected_experiment = name or None
        if not self._observer_follows_selection:
            return
        root = self.experiments_root / name if name else None
        current = self.observer_service.experiment_root
        if current == (root.resolve() if root else None):
            return
        self.observer_service.set_experiment_root(root)
        self.refresh_viewer(quiet=True)

    def _start_selected_experiment(self) -> Any:
        """Build the real source for the selected experiment, when Start is pressed."""
        from rocket_league_ai.gui.services import ServiceError, training_source

        entry = self.repository.entry(self.selected_experiment) if self.selected_experiment else None
        if entry is None:
            raise ServiceError("select an experiment before starting training")
        return training_source(entry, processes=1)

    def closeEvent(self, event: QCloseEvent | None) -> None:
        self._poll_timer.stop()
        for source in (
            self.data_source,
            self.observer_service,
            self.evaluation_page.evaluation_service,
        ):
            close = getattr(source, "close", None)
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
    parser.add_argument(
        "--experiment",
        default=None,
        help="experiment directory the observer watches for published checkpoints",
    )
    args = parser.parse_args(argv)
    app = create_app([sys.argv[0]])
    window = MainWindow(
        data_source=FakeDashboardSource() if args.demo else None,
        experiments_root=args.experiments_root,
        observer_service=ObserverProcessService(
            experiment_root=Path(args.experiment) if args.experiment else None
        ),
    )
    window.show()
    return app.exec()
