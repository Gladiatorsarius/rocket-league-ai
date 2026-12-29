"""The Training Packs page: build the starting setups a run mixes, on the field.

A training pack says where the ball is, how fast it moves, where your car starts,
how many teammates and opponents there are and where they start, how much
randomness each start gets, and how often the pack comes up. Writing that as
coordinates in `environment/packs.py` is exact but slow to picture, so this page
draws the field from above and lets the pieces be dragged into place.

What it saves is the same list of packs the trainer reads: `packs.json` next to
`packs.py`, which a run prefers when it exists. Nothing here invents a pack the
trainer cannot use: every pack is checked by `TrainingPack.issues()` before it is
saved, and the page says what is wrong instead of saving it.

Coordinates are the game's own: x runs across the field, y along it, your goal is
at y = -5120 and the one you attack at y = +5120. The field is 8192 wide and
10240 long, so one pixel is about 13 units at the default window size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rocket_league_ai.environment.training_packs import (
    BALL_RESTING_HEIGHT,
    MAX_TEAM_SIZE,
    PackError,
    TrainingPack,
    load_packs,
    packs_json_file,
    save_packs,
)
from rocket_league_ai.gui.pages.scaffold import PageScaffold
from rocket_league_ai.gui.styles.theme import COLORS
from rocket_league_ai.gui.widgets.common import card

#: Half the field's width, in units: x runs from -4096 to 4096.
FIELD_HALF_WIDTH = 4096.0
#: Half the field's length, in units: y runs from -5120 (your goal) to 5120.
FIELD_HALF_LENGTH = 5120.0
#: The ball's radius in units, drawn to scale so a pack reads like the game.
BALL_RADIUS = 92.75
#: How far a drag has to be from a piece to still count as grabbing it, in pixels.
GRAB_RADIUS = 16.0
#: How far the ball's velocity arrow points away from the ball, in pixels per
#: 1000 units per second of speed. At 6000 (the ball's top speed) the arrow is
#: 90 pixels long, which stays inside the field at any window size.
VELOCITY_PIXELS_PER_1000 = 15.0

Vector = tuple[float, float, float]


def world_to_unit(x: float, y: float) -> tuple[float, float]:
    """A field position as a fraction of the field, (0, 0) at the bottom left.

    The page draws with y up the screen, so the goal at y = -5120 is the bottom
    edge and the one at y = +5120 the top edge, which is how a player thinks of
    the field when their own goal is behind them.
    """
    return ((x + FIELD_HALF_WIDTH) / (2 * FIELD_HALF_WIDTH), (y + FIELD_HALF_LENGTH) / (2 * FIELD_HALF_LENGTH))


def unit_to_world(u: float, v: float) -> tuple[float, float]:
    """The field position a fraction of the field points at, clamped to the field."""
    u = min(1.0, max(0.0, u))
    v = min(1.0, max(0.0, v))
    return (u * 2 * FIELD_HALF_WIDTH - FIELD_HALF_WIDTH, v * 2 * FIELD_HALF_LENGTH - FIELD_HALF_LENGTH)


@dataclass
class PackDraft:
    """One pack being edited: the same fields as `TrainingPack`, but mutable."""

    name: str = "new pack"
    weight: float = 1.0
    car: Vector = (-2048.0, -2560.0, 17.0)
    teammates: list[Vector] = field(default_factory=list)
    opponents: list[Vector] = field(default_factory=lambda: [(2048.0, 2560.0, 17.0)])
    ball: Vector = (0.0, 0.0, BALL_RESTING_HEIGHT)
    ball_velocity: Vector = (0.0, 0.0, 0.0)
    spread: float = 0.0
    velocity_spread: float = 0.0
    boost: float = 33.3

    @classmethod
    def from_pack(cls, pack: TrainingPack) -> PackDraft:
        return cls(
            name=pack.name,
            weight=pack.weight,
            car=pack.car,
            teammates=list(pack.teammates),
            opponents=list(pack.opponents),
            ball=pack.ball,
            ball_velocity=pack.ball_velocity,
            spread=pack.spread,
            velocity_spread=pack.velocity_spread,
            boost=pack.boost,
        )

    def to_pack(self) -> TrainingPack:
        return TrainingPack(
            name=self.name,
            weight=self.weight,
            car=self.car,
            teammates=tuple(self.teammates),
            opponents=tuple(self.opponents),
            ball=self.ball,
            ball_velocity=self.ball_velocity,
            spread=self.spread,
            velocity_spread=self.velocity_spread,
            boost=self.boost,
        )

    def issues(self) -> list[str]:
        return self.to_pack().issues()


class PackField(QWidget):
    """The field from above: drag the ball, your car and the other cars.

    The selected piece is what the position fields move, and the ball's velocity
    is the arrow that leaves it: drag the arrow's tip to say how fast the ball
    starts moving, drag the ball itself to say where it is.
    """

    moved = pyqtSignal()
    selection_changed = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 520)
        self.setMouseTracking(True)
        self.draft: PackDraft | None = None
        #: Which piece is selected: ("ball", -1), ("car", -1), ("teammate", i),
        #: ("opponent", i).
        self.selected: tuple[str, int] = ("ball", -1)
        self._dragging: tuple[str, int] | None = None
        self._dragging_velocity = False

    # -- what the page sets ------------------------------------------------

    def set_draft(self, draft: PackDraft | None) -> None:
        self.draft = draft
        self.selected = ("ball", -1)
        self.update()

    def select(self, kind: str, index: int = -1) -> None:
        self.selected = (kind, index)
        self.selection_changed.emit(self.selection_label())
        self.update()

    def selection_label(self) -> str:
        kind, index = self.selected
        if kind == "ball":
            return "ball"
        if kind == "car":
            return "your car"
        if kind == "teammate":
            return f"teammate {index + 1}"
        return f"opponent {index + 1}"

    def selected_position(self) -> Vector | None:
        """Where the selected piece is, or None when nothing is selected."""
        if self.draft is None:
            return None
        kind, index = self.selected
        if kind == "ball":
            return self.draft.ball
        if kind == "car":
            return self.draft.car
        if kind == "teammate":
            return self.draft.teammates[index] if index < len(self.draft.teammates) else None
        if kind == "opponent":
            return self.draft.opponents[index] if index < len(self.draft.opponents) else None
        return None

    def move_selected_to(self, x: float, y: float) -> None:
        """Put the selected piece at a field position, keeping its height."""
        position = self.selected_position()
        if position is None or self.draft is None:
            return
        moved: Vector = (x, y, position[2])
        kind, index = self.selected
        if kind == "ball":
            self.draft.ball = moved
        elif kind == "car":
            self.draft.car = moved
        elif kind == "teammate" and index < len(self.draft.teammates):
            self.draft.teammates[index] = moved
        elif kind == "opponent" and index < len(self.draft.opponents):
            self.draft.opponents[index] = moved
        self.moved.emit()
        self.update()

    def set_ball_velocity(self, vx: float, vy: float) -> None:
        if self.draft is None:
            return
        self.draft.ball_velocity = (vx, vy, self.draft.ball_velocity[2])
        self.moved.emit()
        self.update()

    # -- geometry ----------------------------------------------------------

    def field_rect(self) -> QRectF:
        """The pitch, as a rectangle that keeps the field's 8192:10240 shape."""
        margin = 26.0
        available_width = max(1.0, self.width() - 2 * margin)
        available_height = max(1.0, self.height() - 2 * margin)
        aspect = (2 * FIELD_HALF_WIDTH) / (2 * FIELD_HALF_LENGTH)
        width = available_width
        height = width / aspect
        if height > available_height:
            height = available_height
            width = height * aspect
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def point_for(self, position: Vector) -> QPointF:
        rect = self.field_rect()
        u, v = world_to_unit(float(position[0]), float(position[1]))
        return QPointF(rect.left() + u * rect.width(), rect.top() + (1.0 - v) * rect.height())

    def position_for(self, point: QPointF) -> tuple[float, float]:
        rect = self.field_rect()
        u = (point.x() - rect.left()) / rect.width()
        v = 1.0 - (point.y() - rect.top()) / rect.height()
        return unit_to_world(u, v)

    def _velocity_tip(self) -> QPointF | None:
        if self.draft is None:
            return None
        start = self.point_for(self.draft.ball)
        vx, vy, _ = self.draft.ball_velocity
        if vx == 0.0 and vy == 0.0:
            return None
        return QPointF(
            start.x() + vx / 1000.0 * VELOCITY_PIXELS_PER_1000,
            start.y() - vy / 1000.0 * VELOCITY_PIXELS_PER_1000,
        )

    # -- painting ----------------------------------------------------------

    def paintEvent(self, event: QPaintEvent | None) -> None:  # Qt override
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.field_rect()
        painter.fillRect(self.rect(), QColor(COLORS["bg"]))
        self._paint_field(painter, rect)
        if self.draft is None:
            painter.setPen(QPen(QColor(COLORS["muted"])))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "No pack selected")
            painter.end()
            return
        self._paint_ball(painter)
        self._paint_cars(painter)
        painter.end()

    def _paint_field(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(QPen(QColor(COLORS["border"]), 2))
        painter.setBrush(QColor("#12241c"))
        painter.drawRoundedRect(rect, 6, 6)

        # The grid is every 1024 units, a quarter of the field's width, so a drag
        # can be aimed without counting pixels.
        painter.setPen(QPen(QColor("#1d3328"), 1, Qt.PenStyle.DotLine))
        for step in range(1, 8):
            x = rect.left() + rect.width() * step / 8
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        for step in range(1, 10):
            y = rect.top() + rect.height() * step / 10
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

        painter.setPen(QPen(QColor(COLORS["muted"]), 1))
        middle = rect.center().y()
        painter.drawLine(QPointF(rect.left(), middle), QPointF(rect.right(), middle))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(rect.center(), rect.width() * 0.09, rect.width() * 0.09)

        # The goal you attack is at the top, your own at the bottom, drawn as the
        # goal mouth's share of the width (1786 of the field's 8192 units), with
        # the goal box in front of each.
        goal_width = rect.width() * (1786.0 / (2 * FIELD_HALF_WIDTH))
        goal_depth = rect.height() * (880.0 / (2 * FIELD_HALF_LENGTH))
        # Their goal is the one you shoot at, drawn in the opponents' colour; your
        # own goal is behind you, in yours.
        painter.setPen(QPen(QColor(COLORS["warning"]), 3))
        painter.drawLine(
            QPointF(rect.center().x() - goal_width / 2, rect.top()),
            QPointF(rect.center().x() + goal_width / 2, rect.top()),
        )
        painter.setPen(QPen(QColor(COLORS["accent"]), 3))
        painter.drawLine(
            QPointF(rect.center().x() - goal_width / 2, rect.bottom()),
            QPointF(rect.center().x() + goal_width / 2, rect.bottom()),
        )
        painter.setPen(QPen(QColor(COLORS["border"]), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(rect.center().x() - goal_width / 2, rect.top(), goal_width, goal_depth))
        painter.drawRect(
            QRectF(rect.center().x() - goal_width / 2, rect.bottom() - goal_depth, goal_width, goal_depth)
        )
        painter.setPen(QPen(QColor(COLORS["muted"]), 1))
        painter.drawText(
            QRectF(rect.left(), rect.top() - 22, rect.width(), 18),
            int(Qt.AlignmentFlag.AlignHCenter),
            "their goal",
        )
        painter.drawText(
            QRectF(rect.left(), rect.bottom() + 4, rect.width(), 18),
            int(Qt.AlignmentFlag.AlignHCenter),
            "your goal",
        )

    def _paint_ball(self, painter: QPainter) -> None:
        assert self.draft is not None
        point = self.point_for(self.draft.ball)
        rect = self.field_rect()
        radius = max(4.0, rect.width() * BALL_RADIUS / (2 * FIELD_HALF_WIDTH))
        painter.setPen(QPen(QColor("#0b0f14"), 1))
        painter.setBrush(QColor("#e8eef7"))
        painter.drawEllipse(point, radius, radius)

        tip = self._velocity_tip()
        if tip is not None:
            painter.setPen(QPen(QColor(COLORS["good"]), 2))
            painter.drawLine(point, tip)
            painter.setBrush(QColor(COLORS["good"]))
            painter.drawEllipse(tip, 4, 4)

        if self.selected[0] == "ball":
            painter.setPen(QPen(QColor(COLORS["accent"]), 2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(point, radius + 6, radius + 6)

    def _paint_cars(self, painter: QPainter) -> None:
        assert self.draft is not None
        blue = QColor(COLORS["accent"])
        orange = QColor(COLORS["warning"])
        pieces: list[tuple[str, int, Vector, QColor, str]] = [("car", -1, self.draft.car, blue, "you")]
        for index, position in enumerate(self.draft.teammates):
            pieces.append(("teammate", index, position, blue, f"M{index + 1}"))
        for index, position in enumerate(self.draft.opponents):
            pieces.append(("opponent", index, position, orange, f"O{index + 1}"))

        for kind, index, position, colour, label in pieces:
            point = self.point_for(position)
            # A car's hitbox is 118 by 84 units; drawn to scale it is a few
            # pixels, so the marker is a fixed 7 pixels with the field's own
            # orientation, and the label says which car it is.
            selected = self.selected == (kind, index)
            painter.setPen(
                QPen(colour, 3 if selected else 2, Qt.PenStyle.DashLine if selected else Qt.PenStyle.SolidLine)
            )
            painter.setBrush(QColor(colour.red(), colour.green(), colour.blue(), 70))
            painter.drawEllipse(point, 7, 7)
            # A short nose towards the ball, because every car starts facing it.
            nose = self.point_for(self.draft.ball)
            length = math.dist([point.x(), point.y()], [nose.x(), nose.y()])
            if length > 0:
                dx = (nose.x() - point.x()) / length
                dy = (nose.y() - point.y()) / length
                painter.drawLine(point, QPointF(point.x() + dx * 13, point.y() + dy * 13))
            painter.setPen(QPen(QColor(COLORS["text"])))
            painter.drawText(QRectF(point.x() + 9, point.y() - 9, 40, 16), label)

    # -- dragging ----------------------------------------------------------

    def _piece_at(self, point: QPointF) -> tuple[str, int] | None:
        if self.draft is None:
            return None
        candidates: list[tuple[str, int, Vector]] = [("ball", -1, self.draft.ball), ("car", -1, self.draft.car)]
        candidates += [("teammate", index, position) for index, position in enumerate(self.draft.teammates)]
        candidates += [("opponent", index, position) for index, position in enumerate(self.draft.opponents)]
        best: tuple[float, str, int] | None = None
        for kind, index, position in candidates:
            candidate = self.point_for(position)
            distance = math.dist([candidate.x(), candidate.y()], [point.x(), point.y()])
            if distance <= GRAB_RADIUS and (best is None or distance < best[0]):
                best = (distance, kind, index)
        if best is None:
            return None
        return (best[1], best[2])

    def mousePressEvent(self, event: QMouseEvent | None) -> None:  # Qt override
        if event is None or self.draft is None or event.button() != Qt.MouseButton.LeftButton:
            return
        point = event.position()
        tip = self._velocity_tip()
        if tip is not None and math.dist([tip.x(), tip.y()], [point.x(), point.y()]) <= GRAB_RADIUS:
            self._dragging = ("ball", -1)
            self._dragging_velocity = True
            return
        piece = self._piece_at(point)
        if piece is None:
            return
        self.select(*piece)
        self._dragging = piece
        self._dragging_velocity = False

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:  # Qt override
        if event is None or self._dragging is None or self.draft is None:
            return
        point = event.position()
        if self._dragging_velocity:
            ball = self.point_for(self.draft.ball)
            vx = (point.x() - ball.x()) / VELOCITY_PIXELS_PER_1000 * 1000.0
            vy = -(point.y() - ball.y()) / VELOCITY_PIXELS_PER_1000 * 1000.0
            self.set_ball_velocity(round(vx), round(vy))
            return
        x, y = self.position_for(point)
        self.move_selected_to(round(x), round(y))

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:  # Qt override
        self._dragging = None
        self._dragging_velocity = False


class PacksPage(PageScaffold):
    """Build, edit and save the training packs a run starts from."""

    def __init__(self, packs_path: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(
            "Training Packs",
            "The starting setups a run mixes: drag the ball and the cars, then save. "
            "A run starts from these instead of only from a kickoff.",
            parent,
        )
        self.packs_path = packs_path
        self.drafts: list[PackDraft] = []
        self.source = ""
        self.unsaved = False

        self.body.addWidget(self._build_builder_card())
        self.body.addWidget(self._build_notes_card())
        self.body.addStretch(1)
        self.refresh_requested.connect(self.reload)
        self.reload()

    # -- building the page -------------------------------------------------

    def _build_builder_card(self) -> QWidget:
        frame, layout = card(
            "Field",
            "Drag the ball, your car, teammates and opponents. Drag the green arrow tip to set the "
            "ball's starting speed.",
        )
        columns = QHBoxLayout()
        columns.setSpacing(16)

        self.field = PackField()
        self.field.moved.connect(self._on_field_moved)
        self.field.selection_changed.connect(self._on_selection_changed)
        columns.addWidget(self.field, 3)

        side = QVBoxLayout()
        side.setSpacing(10)
        self.list = QListWidget()
        self.list.setMinimumWidth(190)
        self.list.currentRowChanged.connect(self._on_pack_selected)
        side.addWidget(QLabel("Packs"))
        side.addWidget(self.list, 2)

        buttons = QHBoxLayout()
        self.add_button = QPushButton("Add")
        self.add_button.clicked.connect(lambda checked=False: self.add_pack())
        self.duplicate_button = QPushButton("Duplicate")
        self.duplicate_button.clicked.connect(lambda checked=False: self.duplicate_pack())
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(lambda checked=False: self.delete_pack())
        for button in (self.add_button, self.duplicate_button, self.delete_button):
            buttons.addWidget(button)
        side.addLayout(buttons)

        form = QFormLayout()
        form.setSpacing(6)
        self.name_edit = QLineEdit()
        self.name_edit.textEdited.connect(self._on_name_edited)
        self.weight_spin = self._double_spin(0.1, 20.0, 0.1, 1)
        self.spread_spin = self._double_spin(0.0, 2048.0, 16.0, 0)
        self.velocity_spread_spin = self._double_spin(0.0, 6000.0, 25.0, 0)
        self.boost_spin = self._double_spin(0.0, 100.0, 1.0, 0)
        self.teammates_spin = QSpinBox()
        self.teammates_spin.setRange(0, MAX_TEAM_SIZE - 1)
        self.teammates_spin.valueChanged.connect(self._on_team_sizes_changed)
        self.opponents_spin = QSpinBox()
        self.opponents_spin.setRange(0, MAX_TEAM_SIZE)
        self.opponents_spin.valueChanged.connect(self._on_team_sizes_changed)
        self.velocity_x_spin = self._double_spin(-6000.0, 6000.0, 50.0, 0)
        self.velocity_y_spin = self._double_spin(-6000.0, 6000.0, 50.0, 0)
        self.position_x_spin = self._double_spin(-FIELD_HALF_WIDTH, FIELD_HALF_WIDTH, 64.0, 0)
        self.position_y_spin = self._double_spin(-FIELD_HALF_LENGTH, FIELD_HALF_LENGTH, 64.0, 0)
        for spin in (self.weight_spin, self.spread_spin, self.velocity_spread_spin, self.boost_spin):
            spin.valueChanged.connect(self._on_form_changed)
        for spin in (self.velocity_x_spin, self.velocity_y_spin):
            spin.valueChanged.connect(self._on_velocity_changed)
        for spin in (self.position_x_spin, self.position_y_spin):
            spin.valueChanged.connect(self._on_position_changed)

        form.addRow("Name", self.name_edit)
        form.addRow("Weight", self.weight_spin)
        form.addRow("Your teammates", self.teammates_spin)
        form.addRow("Opponents", self.opponents_spin)
        form.addRow("Start spread", self.spread_spin)
        form.addRow("Ball speed spread", self.velocity_spread_spin)
        form.addRow("Boost", self.boost_spin)
        form.addRow("Ball speed x", self.velocity_x_spin)
        form.addRow("Ball speed y", self.velocity_y_spin)
        form.addRow("Selected x", self.position_x_spin)
        form.addRow("Selected y", self.position_y_spin)
        side.addLayout(form)

        self.save_button = QPushButton("Save packs")
        self.save_button.clicked.connect(lambda checked=False: self.save())
        self.revert_button = QPushButton("Revert")
        self.revert_button.clicked.connect(lambda checked=False: self.reload())
        save_row = QHBoxLayout()
        save_row.addWidget(self.save_button)
        save_row.addWidget(self.revert_button)
        side.addLayout(save_row)

        self.issues_label = QLabel("")
        self.issues_label.setObjectName("warningBanner")
        self.issues_label.setWordWrap(True)
        self.issues_label.setVisible(False)
        side.addWidget(self.issues_label)

        column = QWidget()
        column.setLayout(side)
        columns.addWidget(column, 2)
        layout.addLayout(columns)
        return frame

    def _build_notes_card(self) -> QWidget:
        frame, layout = card(
            "What the numbers mean",
            "Every value on this page reaches the trainer exactly as shown.",
        )
        notes = QLabel(
            "Weight: how often this pack comes up, relative to the others. 1 is normal, 3 is three times as often.\n"
            "Start spread: randomness added to every start position, in units per axis, so no two episodes start "
            "identically. 128 is about a car's length.\n"
            "Ball speed spread: randomness added to the ball's starting speed, in units per second.\n"
            "Boost: how much boost your cars start with, 0 to 100.\n"
            "The field is 8192 wide and 10240 long, your goal is at the bottom, and every car starts facing the ball."
        )
        notes.setObjectName("detailCaption")
        notes.setWordWrap(True)
        layout.addWidget(notes)
        self.source_label = QLabel("")
        self.source_label.setObjectName("detailCaption")
        self.source_label.setWordWrap(True)
        layout.addWidget(self.source_label)
        return frame

    @staticmethod
    def _double_spin(low: float, high: float, step: float, decimals: int) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setKeyboardTracking(False)
        return spin

    # -- loading and saving ------------------------------------------------

    def reload(self) -> None:
        """Read the packs a run would use, and show the first one.

        A builder file that does not exist yet is not an error: the page starts
        from the packs a run uses now, so the first save is a change to them
        rather than a blank field.
        """
        self.clear_error()
        path = Path(self.packs_path) if self.packs_path is not None else packs_json_file()
        try:
            packs = load_packs(path if path.exists() else None)
        except PackError as exc:
            self.show_error(str(exc))
            packs = ()
        self.drafts = [PackDraft.from_pack(pack) for pack in packs]
        self.source = str(path)
        self.unsaved = False
        self.list.clear()
        for draft in self.drafts:
            self.list.addItem(QListWidgetItem(draft.name))
        if self.drafts:
            self.list.setCurrentRow(0)
            self.set_status(f"{len(self.drafts)} packs", "good")
        else:
            self.field.set_draft(None)
            self.set_status("no packs", "warning")
        self.source_label.setText(
            f"Loaded from {self.source}. Saving writes the same file, and a run prefers it over packs.py."
        )
        self._update_issues()

    def save(self) -> None:
        """Check every pack, then write the list the trainer will read."""
        self.clear_error()
        drafts = [draft.to_pack() for draft in self.drafts]
        try:
            path = save_packs(drafts, self.packs_path)
        except PackError as exc:
            self.show_error(str(exc))
            return
        except OSError as exc:
            self.show_error(f"cannot write the packs: {exc}")
            return
        self.unsaved = False
        self.source_label.setText(f"Saved to {path}. The next run starts from these packs.")
        self.set_status(f"saved {len(drafts)} packs", "good")

    def add_pack(self) -> None:
        draft = PackDraft(name=self._unique_name("new pack"))
        self.drafts.append(draft)
        self._reload_list(select=len(self.drafts) - 1)
        self.unsaved = True

    def duplicate_pack(self) -> None:
        draft = self.current_draft()
        if draft is None:
            return
        copy = replace(
            draft,
            name=self._unique_name(f"{draft.name} copy"),
            teammates=list(draft.teammates),
            opponents=list(draft.opponents),
        )
        self.drafts.append(copy)
        self._reload_list(select=len(self.drafts) - 1)
        self.unsaved = True

    def delete_pack(self) -> None:
        row = self.list.currentRow()
        if row < 0 or row >= len(self.drafts):
            return
        del self.drafts[row]
        self._reload_list(select=min(row, len(self.drafts) - 1))
        self.unsaved = True

    def _reload_list(self, select: int) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for draft in self.drafts:
            self.list.addItem(QListWidgetItem(draft.name))
        self.list.blockSignals(False)
        if self.drafts:
            self.list.setCurrentRow(max(0, min(select, len(self.drafts) - 1)))
        else:
            self.field.set_draft(None)
        self._update_issues()

    def _unique_name(self, base: str) -> str:
        names = {draft.name for draft in self.drafts}
        if base not in names:
            return base
        index = 2
        while f"{base} {index}" in names:
            index += 1
        return f"{base} {index}"

    # -- what the widgets ask ----------------------------------------------

    def current_draft(self) -> PackDraft | None:
        row = self.list.currentRow()
        if row < 0 or row >= len(self.drafts):
            return None
        return self.drafts[row]

    def _on_pack_selected(self, row: int) -> None:
        draft = self.current_draft()
        self.field.set_draft(draft)
        if draft is None:
            return
        for widget, value in (
            (self.name_edit, draft.name),
            (self.weight_spin, draft.weight),
            (self.spread_spin, draft.spread),
            (self.velocity_spread_spin, draft.velocity_spread),
            (self.boost_spin, draft.boost),
            (self.velocity_x_spin, draft.ball_velocity[0]),
            (self.velocity_y_spin, draft.ball_velocity[1]),
        ):
            widget.blockSignals(True)
            if isinstance(widget, QLineEdit):
                widget.setText(str(value))
            else:
                widget.setValue(float(value))
            widget.blockSignals(False)
        self.teammates_spin.blockSignals(True)
        self.teammates_spin.setValue(len(draft.teammates))
        self.teammates_spin.blockSignals(False)
        self.opponents_spin.blockSignals(True)
        self.opponents_spin.setValue(len(draft.opponents))
        self.opponents_spin.blockSignals(False)
        self._on_selection_changed(self.field.selection_label())
        self._update_issues()

    def _on_selection_changed(self, _label: str) -> None:
        position = self.field.selected_position()
        if position is None:
            return
        for spin, value in ((self.position_x_spin, position[0]), (self.position_y_spin, position[1])):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)

    def _on_field_moved(self) -> None:
        draft = self.current_draft()
        if draft is None:
            return
        self.unsaved = True
        for spin, value in (
            (self.velocity_x_spin, draft.ball_velocity[0]),
            (self.velocity_y_spin, draft.ball_velocity[1]),
        ):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)
        self._on_selection_changed(self.field.selection_label())
        self._update_issues()

    def _on_name_edited(self, text: str) -> None:
        draft = self.current_draft()
        if draft is None:
            return
        draft.name = text
        item = self.list.currentItem()
        if item is not None:
            item.setText(text)
        self.unsaved = True
        self._update_issues()

    def _on_form_changed(self) -> None:
        draft = self.current_draft()
        if draft is None:
            return
        draft.weight = self.weight_spin.value()
        draft.spread = self.spread_spin.value()
        draft.velocity_spread = self.velocity_spread_spin.value()
        draft.boost = self.boost_spin.value()
        self.unsaved = True
        self.field.update()
        self._update_issues()

    def _on_velocity_changed(self) -> None:
        draft = self.current_draft()
        if draft is None:
            return
        draft.ball_velocity = (
            self.velocity_x_spin.value(),
            self.velocity_y_spin.value(),
            draft.ball_velocity[2],
        )
        self.unsaved = True
        self.field.update()
        self._update_issues()

    def _on_position_changed(self) -> None:
        self.field.move_selected_to(self.position_x_spin.value(), self.position_y_spin.value())

    def _on_team_sizes_changed(self) -> None:
        draft = self.current_draft()
        if draft is None:
            return
        wanted_teammates = self.teammates_spin.value()
        while len(draft.teammates) > wanted_teammates:
            draft.teammates.pop()
        while len(draft.teammates) < wanted_teammates:
            draft.teammates.append((-1024.0 * (len(draft.teammates) + 1), -2560.0, 17.0))
        wanted_opponents = self.opponents_spin.value()
        while len(draft.opponents) > wanted_opponents:
            draft.opponents.pop()
        while len(draft.opponents) < wanted_opponents:
            draft.opponents.append((1024.0 * (len(draft.opponents) + 1), 2560.0, 17.0))
        self.unsaved = True
        self.field.update()
        self._update_issues()

    def _update_issues(self) -> None:
        problems: list[str] = []
        for draft in self.drafts:
            problems.extend(draft.issues())
        self.issues_label.setText("\n".join(problems))
        self.issues_label.setVisible(bool(problems))
        self.save_button.setEnabled(not problems and bool(self.drafts))
        if problems:
            self.set_status("needs fixing", "warning")
        elif self.drafts:
            self.set_status(
                "unsaved changes" if self.unsaved else f"{len(self.drafts)} packs",
                "warning" if self.unsaved else "good",
            )


def build_page(**_: Any) -> PacksPage:
    """The page the window builds, with no arguments it needs to know about."""
    return PacksPage()
