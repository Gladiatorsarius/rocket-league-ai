"""The frame every data page shares: title, honest status badge, error banner, scroll body.

A page never invents a state: it either shows what the service returned, says the
thing is not implemented in this milestone, or shows the error that stopped it.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from rocket_league_ai.gui.widgets.common import StatusBadge


class PageScaffold(QWidget):
    """Header, status badge, error banner and a scrollable body."""

    refresh_requested = pyqtSignal()

    def __init__(self, title: str, subtitle: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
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
