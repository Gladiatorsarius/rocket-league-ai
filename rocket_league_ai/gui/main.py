from __future__ import annotations

import sys
from typing import cast

from PyQt6.QtCore import Qt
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

from rocket_league_ai.dashboard.fake_data import FakeDashboardSource
from rocket_league_ai.dashboard.models import DashboardDataSource
from rocket_league_ai.gui.pages.dashboard import DashboardPage
from rocket_league_ai.gui.styles.theme import STYLESHEET
from rocket_league_ai.gui.widgets.common import StatusBadge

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
    def __init__(self, data_source: DashboardDataSource | None = None) -> None:
        super().__init__()
        self.data_source: DashboardDataSource = (
            data_source if data_source is not None else FakeDashboardSource()
        )
        self.last_refresh_error: Exception | None = None
        self.nav_buttons: dict[str, QPushButton] = {}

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
        self.dashboard.command_requested.connect(self._on_command_requested)
        self.dashboard.refresh_requested.connect(self.refresh_dashboard)
        self.dashboard.open_viewer_requested.connect(
            lambda: self.show_page("Simulation Viewer / RLViser")
        )
        self.dashboard.open_logs_requested.connect(lambda: self.show_page("Logs and Diagnostics"))
        self.pages_stack.addWidget(self.dashboard)

        self.placeholder_pages: dict[str, QWidget] = {}
        for name in PAGE_NAMES[1:]:
            page = self._build_placeholder_page(name)
            self.placeholder_pages[name] = page
            self.pages_stack.addWidget(page)

        root_layout.addWidget(self.pages_stack, 1)
        self.setCentralWidget(root)

        self.show_page("Dashboard")
        self.refresh_dashboard()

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
        footer = QLabel("Milestone 1 · Dashboard demo\nFake data — no training backend")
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
            "Only the Dashboard is implemented in this milestone. "
            "This page is reserved for a later phase and shows no fake functionality."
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

    def refresh_dashboard(self) -> None:
        try:
            snapshot = self.data_source.snapshot()
        except Exception as exc:  # keep the GUI alive and surface the failure
            self.last_refresh_error = exc
            self.statusBar().showMessage(f"Dashboard refresh failed: {exc}", 10000)
            return
        self.last_refresh_error = None
        self.dashboard.update_snapshot(snapshot)
        suffix = " · demo data (fake values)" if snapshot.is_demo else ""
        self.statusBar().showMessage(f"Dashboard updated{suffix}", 4000)

    def _on_command_requested(self, command: str) -> None:
        labels = {"start": "Start", "pause": "Pause", "resume": "Resume", "stop": "Stop"}
        label = labels.get(command, command)
        self.statusBar().showMessage(
            f"{label} requested. Training controls are not connected to a training process in this milestone.",
            6000,
        )


def create_app(argv: list[str] | None = None) -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv if argv is None else argv)
    else:
        app = cast(QApplication, app)
    app.setApplicationName("Rocket League AI")
    app.setOrganizationName("Rocket League AI")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    return app


def main() -> int:
    app = create_app(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()
