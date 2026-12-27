from __future__ import annotations

from collections.abc import Iterable, Mapping

from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from rocket_league_ai.gui.styles.theme import BADGE_TONES, COLORS


class StatusBadge(QLabel):
    def __init__(self, text: str = "", tone: str = "neutral", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.set_status(text, tone)

    def set_status(self, text: str, tone: str = "neutral") -> None:
        self.setText(text)
        background, foreground = BADGE_TONES.get(tone, BADGE_TONES["neutral"])
        self.setStyleSheet(
            f"QLabel {{ background-color: {background}; color: {foreground}; "
            "border-radius: 9px; padding: 2px 9px; font-size: 11px; font-weight: 600; }"
        )


class MetricCard(QFrame):
    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.setAccessibleName(f"Metric: {title}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("metricTitle")
        self.value_label = QLabel("—")
        self.value_label.setObjectName("metricValue")
        self.value_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.subtitle_label = QLabel("")
        self.subtitle_label.setObjectName("metricSubtitle")
        self.subtitle_label.setWordWrap(True)

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.subtitle_label)

    def set_metric(self, value: str, subtitle: str = "") -> None:
        self.value_label.setText(value)
        self.subtitle_label.setText(subtitle)
        self.subtitle_label.setVisible(bool(subtitle))


class DetailGrid(QWidget):
    def __init__(
        self,
        captions: Mapping[str, str],
        parent: QWidget | None = None,
        caption_width: int = 118,
    ) -> None:
        super().__init__(parent)
        self.values: dict[str, QLabel] = {}
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)

        for row, (key, caption) in enumerate(captions.items()):
            caption_label = QLabel(caption)
            caption_label.setObjectName("detailCaption")
            caption_label.setMinimumWidth(caption_width)
            caption_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            value_label = QLabel("—")
            value_label.setObjectName("detailValue")
            value_label.setWordWrap(True)
            value_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            grid.addWidget(caption_label, row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(value_label, row, 1)
            self.values[key] = value_label

    def set_values(self, values: Mapping[str, str]) -> None:
        for key, value in values.items():
            self.values[key].setText(value)


class ResourceBar(QWidget):
    def __init__(self, name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.name_label = QLabel(name)
        self.name_label.setObjectName("detailCaption")
        self.value_label = QLabel("Unavailable")
        self.value_label.setObjectName("detailValue")
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.name_label)
        row.addStretch(1)
        row.addWidget(self.value_label)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout.addLayout(row)
        layout.addWidget(self.bar)

    def set_resource(self, percent: float | None, detail: str) -> None:
        self.value_label.setText(detail)
        if percent is None:
            self.bar.setVisible(False)
            return
        clamped = max(0.0, min(100.0, percent))
        self.bar.setVisible(True)
        self.bar.setValue(round(clamped))
        colour = COLORS["accent"]
        if clamped >= 92:
            colour = COLORS["danger"]
        elif clamped >= 80:
            colour = COLORS["warning"]
        self.bar.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {colour}; border-radius: 5px; }}"
        )


class TrendChart(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._points: list[tuple[int, float]] = []
        self._hover_index: int | None = None
        self.setMinimumHeight(210)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMouseTracking(True)
        self.setAccessibleName("Recent training reward trend chart")

    @property
    def points(self) -> list[tuple[int, float]]:
        return list(self._points)

    def set_points(self, points: Iterable[tuple[int, float]]) -> None:
        self._points = [(int(iteration), float(value)) for iteration, value in points]
        self._hover_index = None
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(54.0, 14.0, max(10.0, self.width() - 68.0), max(10.0, self.height() - 44.0))

    def _bounds(self) -> tuple[float, float, float, float]:
        iterations = [point[0] for point in self._points]
        values = [point[1] for point in self._points]
        min_iteration, max_iteration = min(iterations), max(iterations)
        min_value, max_value = min(values), max(values)
        if min_value == max_value:  # noqa: SIM108 - a flat series needs a different padding rule
            padding = abs(min_value) * 0.1 or 1.0
        else:
            padding = (max_value - min_value) * 0.12
        return float(min_iteration), float(max_iteration), min_value - padding, max_value + padding

    def _x_for(self, iteration: float, plot: QRectF, min_iteration: float, max_iteration: float) -> float:
        if max_iteration == min_iteration:
            return plot.center().x()
        return plot.left() + (iteration - min_iteration) / (max_iteration - min_iteration) * plot.width()

    def _y_for(self, value: float, plot: QRectF, low: float, high: float) -> float:
        return plot.bottom() - (value - low) / (high - low) * plot.height()

    def paintEvent(self, event: QPaintEvent | None) -> None:  # Qt override
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        plot = self._plot_rect()

        if not self._points:
            painter.setPen(QColor(COLORS["muted"]))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No reward history available")
            return

        min_iteration, max_iteration, low, high = self._bounds()
        grid_pen = QPen(QColor(COLORS["border"]))
        grid_pen.setWidthF(1.0)
        font = painter.font()
        font.setPointSizeF(8.5)
        painter.setFont(font)

        for step in range(4):
            fraction = step / 3
            y = plot.bottom() - fraction * plot.height()
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            value = low + fraction * (high - low)
            painter.setPen(QColor(COLORS["muted"]))
            painter.drawText(
                QRectF(0.0, y - 8.0, plot.left() - 8.0, 16.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{value:.2f}",
            )

        coordinates = [
            QPointF(
                self._x_for(iteration, plot, min_iteration, max_iteration),
                self._y_for(value, plot, low, high),
            )
            for iteration, value in self._points
        ]

        line_path = QPainterPath(coordinates[0])
        for point in coordinates[1:]:
            line_path.lineTo(point)

        if len(coordinates) > 1:
            area_path = QPainterPath(line_path)
            area_path.lineTo(coordinates[-1].x(), plot.bottom())
            area_path.lineTo(coordinates[0].x(), plot.bottom())
            area_path.closeSubpath()
            painter.fillPath(area_path, QColor(77, 163, 255, 45))

        line_pen = QPen(QColor(COLORS["accent"]))
        line_pen.setWidthF(2.2)
        line_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(line_pen)
        painter.drawPath(line_path)

        last_point = coordinates[-1]
        painter.setBrush(QColor(COLORS["accent"]))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(last_point, 3.5, 3.5)

        painter.setPen(QColor(COLORS["muted"]))
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 6.0, 120.0, 16.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"iter {int(min_iteration):,}",
        )
        painter.drawText(
            QRectF(plot.right() - 120.0, plot.bottom() + 6.0, 120.0, 16.0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"iter {int(max_iteration):,}",
        )

        if self._hover_index is not None and 0 <= self._hover_index < len(coordinates):
            hover_point = coordinates[self._hover_index]
            hover_pen = QPen(QColor(COLORS["muted"]))
            hover_pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(hover_pen)
            painter.drawLine(QPointF(hover_point.x(), plot.top()), QPointF(hover_point.x(), plot.bottom()))
            painter.setBrush(QColor(COLORS["text"]))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(hover_point, 4.0, 4.0)

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:  # Qt override
        if event is None or not self._points:
            super().mouseMoveEvent(event)
            return
        plot = self._plot_rect()
        position = event.position()
        if not plot.adjusted(-12.0, -12.0, 12.0, 12.0).contains(position):
            self._clear_hover()
            return
        min_iteration, max_iteration, _, _ = self._bounds()
        xs = [
            self._x_for(iteration, plot, min_iteration, max_iteration)
            for iteration, _ in self._points
        ]
        index = min(range(len(xs)), key=lambda i: abs(xs[i] - position.x()))
        if index != self._hover_index:
            self._hover_index = index
            iteration, value = self._points[index]
            QToolTip.showText(
                event.globalPosition().toPoint(),
                f"PPO iteration {iteration:,}\nAverage reward {value:.3f}",
                self,
            )
            self.update()

    def leaveEvent(self, event: QEvent | None) -> None:  # Qt override
        self._clear_hover()
        super().leaveEvent(event)

    def _clear_hover(self) -> None:
        if self._hover_index is not None:
            self._hover_index = None
            QToolTip.hideText()
            self.update()


def card(
    title: str, subtitle: str = "", chip: QLabel | None = None
) -> tuple[QFrame, QVBoxLayout]:
    """A titled panel, the container every page builds its content from."""
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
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
    return frame, layout


def eyebrow(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("sectionEyebrow")
    return label


def divider() -> QFrame:
    line = QFrame()
    line.setObjectName("divider")
    line.setFixedHeight(1)
    return line
