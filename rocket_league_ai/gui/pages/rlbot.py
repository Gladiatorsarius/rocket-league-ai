"""The Play vs AI / RLBot page: what a match needs, and what is missing.

RLBot starts the match, not this window. So the page does the thing that belongs
here: it checks, before a person loads the bot in game, that RLBot is installed and
pinned, that the experiment's checkpoint loads into an agent, and what the
observation will not be able to see from an RLBot packet. Each check says what it
found and, when it failed, what to do about it.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from rocket_league_ai.gui.pages.scaffold import ExperimentSelector, PageScaffold
from rocket_league_ai.gui.services import ExperimentRepository
from rocket_league_ai.gui.widgets.common import card
from rocket_league_ai.integrations.rlbot_agent import Diagnostic, diagnose, rlbot_status

_DIAGNOSTIC_COLUMNS = ("Check", "State", "What it found", "What to do")

#: The project root, so the page can show the config files this project ships.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

#: The two files this project ships for RLBot.
BOT_CONFIG_NAME = "rlbot.toml"
LOOKS_CONFIG_NAME = "looks.toml"


class RLBotPage(PageScaffold):
    def __init__(
        self,
        repository: ExperimentRepository | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Play vs AI / RLBot",
            "Checks a match needs before the bot is loaded in game. RLBot starts the match; "
            "this window never does.",
            parent,
        )
        self.repository = (
            repository if repository is not None else ExperimentRepository("experiments")
        )
        self.diagnostics: tuple[Diagnostic, ...] = ()

        self.selector_card, selector_layout = card(
            "Experiment",
            "The agent plays the selected experiment's newest published checkpoint.",
        )
        self.selector = ExperimentSelector(self.repository)
        self.selector.selection_changed.connect(lambda name: self.refresh())
        selector_layout.addWidget(self.selector)
        selector_layout.addStretch(1)
        self.selector_card.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum
        )
        self.body.addWidget(self.selector_card)

        self.body.addWidget(self._build_diagnostics_card())
        self.body.addWidget(self._build_config_card())

        self._show_config_files()
        self.refresh_requested.connect(self.refresh)
        self.refresh()

    # -- the checks -------------------------------------------------------

    def _build_diagnostics_card(self) -> QWidget:
        frame, layout = card(
            "Before a match",
            "Each check runs here, against this machine, and says what it found.",
        )
        self.status_label = QLabel("")
        self.status_label.setObjectName("detailCaption")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.table = QTableWidget(0, len(_DIAGNOSTIC_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(_DIAGNOSTIC_COLUMNS))
        vertical_header = self.table.verticalHeader()
        if vertical_header is not None:
            vertical_header.setVisible(False)
            vertical_header.setDefaultSectionSize(30)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)
        # A stretch at the end takes the spare height, so a card that grows spreads
        # nothing between its own header and its content.
        layout.addStretch(1)
        frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        return frame

    def _build_config_card(self) -> QWidget:
        frame, layout = card(
            "The bot configuration",
            "Both files ship in this project. RLBot loads bot/rlbot.toml, which names the looks "
            "file and the agent module, and starts the match.",
        )
        layout.setSpacing(6)
        self.config_paths: dict[str, QLabel] = {}
        self.config_texts: dict[str, QPlainTextEdit] = {}
        for name in (BOT_CONFIG_NAME, LOOKS_CONFIG_NAME):
            path_label = QLabel("")
            path_label.setObjectName("detailCaption")
            path_label.setWordWrap(True)
            layout.addWidget(path_label)
            text = QPlainTextEdit("")
            text.setReadOnly(True)
            text.setFixedHeight(132 if name == BOT_CONFIG_NAME else 150)
            layout.addWidget(text)
            self.config_paths[name] = path_label
            self.config_texts[name] = text

        self.note_label = QLabel(
            "This page cannot start a match, and it does not pretend to: RLBot launches the "
            "agent, and the agent plays the checkpoint the checks above approved."
        )
        self.note_label.setObjectName("detailCaption")
        self.note_label.setWordWrap(True)
        layout.addWidget(self.note_label)
        layout.addStretch(1)
        frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        return frame

    # -- what the page shows ---------------------------------------------

    def refresh(self) -> None:
        self.clear_error()
        self.selector.refresh()
        entry = self.selector.current_entry
        status = rlbot_status()
        self.status_label.setText(status.describe())
        if entry is None:
            self.diagnostics = (
                Diagnostic(
                    name="experiment",
                    ok=False,
                    message="No experiment selected.",
                    hint="select an experiment so the checks can look for its checkpoint",
                ),
            )
            self._fill_table()
            self.set_status("No experiment", "warning")
            return
        if entry.config is None:
            self.diagnostics = (
                Diagnostic(
                    name="configuration",
                    ok=False,
                    message=entry.error or f"{entry.config_path} does not exist yet.",
                    hint="save a configuration for this experiment first",
                ),
            )
            self._fill_table()
            self.set_status("No configuration", "warning")
            return
        try:
            self.diagnostics = diagnose(entry.config, Path(entry.root))
        except Exception as exc:  # a broken checkpoint is reported, not raised into Qt
            self.diagnostics = (
                Diagnostic(
                    name="checkpoint",
                    ok=False,
                    message=str(exc),
                    hint="check the checkpoint",
                ),
            )
            self.show_error(str(exc))
        self._fill_table()
        failed = [check for check in self.diagnostics if not check.ok]
        if failed:
            self.set_status(f"{len(failed)} check{'s' if len(failed) != 1 else ''} failed", "danger")
        else:
            self.set_status("Ready for a match", "good")

    def _show_config_files(self) -> None:
        """Show what the project ships, and say so when a file is missing."""
        for name in (BOT_CONFIG_NAME, LOOKS_CONFIG_NAME):
            path = PROJECT_ROOT / "bot" / name
            self.config_paths[name].setText(str(path))
            if path.is_file():
                self.config_texts[name].setPlainText(path.read_text(encoding="utf-8"))
            else:
                self.config_texts[name].setPlainText(
                    f"{path} is missing from this project; RLBot needs it to load the bot."
                )

    def _fill_table(self) -> None:
        self.table.setRowCount(len(self.diagnostics))
        # Size the table to the checks it holds: a fixed tall table leaves a block of
        # empty rows that looks like missing data.
        self.table.setFixedHeight(min(38 + len(self.diagnostics) * 30 + 4, 260))
        for row, check in enumerate(self.diagnostics):
            # A check that passed has nothing to do, so it shows no advice.
            values = (
                check.name,
                "ok" if check.ok else "failed",
                check.message,
                "" if check.ok else check.hint,
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                self.table.setItem(row, column, item)
