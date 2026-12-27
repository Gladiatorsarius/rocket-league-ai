"""The frame every data page shares: title, honest status badge, error banner, scroll body.

A page never invents a state: it either shows what the service returned, says the
thing is not implemented in this milestone, or shows the error that stopped it.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from rocket_league_ai.gui.services import ExperimentEntry, ExperimentRepository
from rocket_league_ai.gui.widgets.common import StatusBadge


class PageScaffold(QWidget):
    """Header, status badge, error banner and a scrollable body."""

    refresh_requested = pyqtSignal()

    def __init__(self, title: str, subtitle: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # The page paints its own background, so it reads correctly on its own as
        # well as inside the main window: a screenshot or a page shown by a test
        # would otherwise be light grey behind the page's own light title.
        self.setObjectName("pageRoot")
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 14)
        root.setSpacing(12)

        self.error_banner = QLabel("")
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.setVisible(False)
        root.addWidget(self.error_banner)

        header = QHBoxLayout()
        header.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(3)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("pageTitle")
        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setObjectName("pageSubtitle")
        self.subtitle_label.setWordWrap(True)
        left.addWidget(self.title_label)
        left.addWidget(self.subtitle_label)
        header.addLayout(left, 1)

        self.status_badge = StatusBadge("Loading", "neutral")
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setObjectName("refreshButton")
        self.refresh_button.clicked.connect(lambda checked=False: self.refresh_requested.emit())
        header.addWidget(self.status_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.refresh_button, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(header)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("dashboardContent")
        self.body = QVBoxLayout(content)
        self.body.setContentsMargins(0, 0, 6, 6)
        self.body.setSpacing(14)
        self.scroll_area.setWidget(content)
        root.addWidget(self.scroll_area, 1)

    def set_status(self, text: str, tone: str = "neutral") -> None:
        self.status_badge.set_status(text, tone)

    def show_error(self, message: str) -> None:
        reason = message.strip()
        if not reason.endswith((".", "!", "?")):
            reason += "."
        self.error_banner.setText(f"Could not read this page: {reason}")
        self.error_banner.setVisible(True)

    def clear_error(self) -> None:
        if self.error_banner.isVisible():
            self.error_banner.setText("")
            self.error_banner.setVisible(False)


def not_implemented_panel(what: str, reason: str) -> QFrame:
    """The honest state for a feature whose backend does not exist yet."""
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(8)
    title = QLabel(f"{what}: not implemented in this milestone")
    title.setObjectName("sectionTitle")
    title.setWordWrap(True)
    badge = StatusBadge("Not implemented", "warning")
    detail = QLabel(reason)
    detail.setObjectName("sectionSubtitle")
    detail.setWordWrap(True)
    layout.addWidget(title)
    layout.addWidget(badge, 0, Qt.AlignmentFlag.AlignLeft)
    layout.addWidget(detail)
    return frame


class ExperimentSelector(QWidget):
    """Pick one experiment directory; the page reads its configuration from it."""

    selection_changed = pyqtSignal(str)

    def __init__(self, repository: ExperimentRepository, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.repository = repository
        self.entries: tuple[ExperimentEntry, ...] = ()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(240)
        self.combo.currentTextChanged.connect(self._on_changed)
        self.path_label = QLabel("")
        self.path_label.setObjectName("detailCaption")
        self.path_label.setWordWrap(True)
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.combo)
        layout.addWidget(self.path_label, 1)

    def refresh(self) -> tuple[ExperimentEntry, ...]:
        self.entries = self.repository.entries()
        names = [entry.name for entry in self.entries]
        previous = self.combo.currentText()
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems(names)
        if previous in names:
            self.combo.setCurrentText(previous)
        self.combo.blockSignals(False)
        self._update_path()
        return self.entries

    @property
    def current_entry(self) -> ExperimentEntry | None:
        name = self.combo.currentText()
        for entry in self.entries:
            if entry.name == name:
                return entry
        return None

    def _on_changed(self, name: str) -> None:
        del name
        self._update_path()
        self.selection_changed.emit(self.combo.currentText())

    def _update_path(self) -> None:
        entry = self.current_entry
        self.path_label.setText(str(entry.config_path) if entry is not None else "No experiment selected.")
