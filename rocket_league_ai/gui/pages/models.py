"""The Models / Networks page: the actor and critic implementations the registry finds.

Discovery is all this page does. Whether a network fits an environment depends on
the observation and action size, which the training process reads from a real
environment reset; the GUI does not build one and therefore does not claim a
compatibility it has not checked.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QWidget

from rocket_league_ai.ai.registry import NetworkEntry
from rocket_league_ai.gui.pages.scaffold import ExperimentSelector, PageScaffold, not_implemented_panel
from rocket_league_ai.gui.services import ExperimentRepository, NetworkRegistryService
from rocket_league_ai.gui.widgets.common import card

_COLUMNS = ("Role", "Registry key", "Module", "Description")


class ModelsPage(PageScaffold):
    def __init__(
        self,
        repository: ExperimentRepository | None = None,
        service: NetworkRegistryService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Models / Networks",
            "Actor and critic implementations found by the network registry for the selected experiment.",
            parent,
        )
        self.repository = repository if repository is not None else ExperimentRepository("experiments")
        self.service = service if service is not None else NetworkRegistryService()
        self.entries: tuple[NetworkEntry, ...] = ()
        self.search_paths: tuple[str, ...] = ()
        self.discovery_failed = False

        self.selector_card, selector_layout = card(
            "Experiment",
            "Search paths come from the selected experiment's networks configuration.",
        )
        self.selector = ExperimentSelector(self.repository)
        self.selector.selection_changed.connect(lambda name: self.refresh())
        selector_layout.addWidget(self.selector)
        self.search_paths_label = QLabel("")
        self.search_paths_label.setObjectName("detailCaption")
        self.search_paths_label.setWordWrap(True)
        selector_layout.addWidget(self.search_paths_label)

        self.body.addWidget(self.selector_card)
        self.body.addWidget(self._build_registry_card())
        self.body.addWidget(self._build_compatibility_card())
        self.body.addWidget(
            not_implemented_panel(
                "Building and editing networks",
                "Networks are built inside the training process. This page lists what the registry "
                "finds; it does not build, train or edit an implementation.",
            )
        )
        self.body.addStretch(1)

        self.refresh_requested.connect(self.refresh)
        self.refresh()

    def _build_registry_card(self) -> QWidget:
        frame, layout = card("Registered networks", "Every build_actor and build_critic the registry finds.")
        self.table = QTableWidget(0, len(_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(_COLUMNS))
        vertical_header = self.table.verticalHeader()
        if vertical_header is not None:
            vertical_header.setVisible(False)
            vertical_header.setDefaultSectionSize(30)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
            for column in (0, 2):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table)

        self.empty_label = QLabel("")
        self.empty_label.setObjectName("detailCaption")
        self.empty_label.setWordWrap(True)
        self.empty_label.setVisible(False)
        layout.addWidget(self.empty_label)
        return frame

    def _build_compatibility_card(self) -> QWidget:
        frame, layout = card(
            "Compatibility",
            "What this page can and cannot tell about a network.",
        )
        self.compatibility_label = QLabel("")
        self.compatibility_label.setObjectName("detailValue")
        self.compatibility_label.setWordWrap(True)
        layout.addWidget(self.compatibility_label)
        return frame

    def refresh(self) -> None:
        self.clear_error()
        self.selector.refresh()
        entry = self.selector.current_entry
        if entry is None:
            self.entries = ()
            self.search_paths = ()
            self.search_paths_label.setText(
                "No experiment selected. An experiment's networks configuration names the search paths."
            )
            self.set_status("No experiment", "warning")
            self._fill_table()
            return
        if entry.error is not None:
            self.entries = ()
            self.search_paths = ()
            self.search_paths_label.setText(str(entry.config_path))
            self.set_status("Configuration error", "danger")
            self.show_error(entry.error)
            self._fill_table()
            return
        config = entry.config
        self.search_paths = config.networks.search_paths if config is not None else ()
        self.search_paths_label.setText(
            f"Search paths: {', '.join(self.search_paths)}" if self.search_paths else "Search paths: none configured"
        )
        entries, error = self.service.discover(self.search_paths)
        self.entries = entries
        self.discovery_failed = error is not None
        if error is not None:
            self.set_status("Discovery error", "danger")
            self.show_error(error)
        elif not self.search_paths:
            self.set_status("No search paths", "warning")
        elif not entries:
            self.set_status("Nothing registered", "warning")
        else:
            count = len(entries)
            self.set_status(f"{count} network{'s' if count != 1 else ''}", "good")
        self._fill_table()

    def _fill_table(self) -> None:
        self.table.setRowCount(len(self.entries))
        for row, entry in enumerate(self.entries):
            values = (entry.role, entry.key, entry.module_name, entry.description or "—")
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                if column == 2:
                    item.setToolTip(entry.path)
                self.table.setItem(row, column, item)
        height = 38 + max(1, len(self.entries)) * 30 + 4
        self.table.setFixedHeight(min(height, 240))

        if self.entries:
            self.empty_label.setVisible(False)
        else:
            self.empty_label.setVisible(True)
            if self.discovery_failed:
                self.empty_label.setText(
                    "Discovery failed, so this page cannot say what is registered. The error is shown above."
                )
            elif not self.search_paths:
                self.empty_label.setText(
                    "No search paths are configured for this experiment, so nothing was looked for. "
                    "An empty registry is a valid state: the project commits no network implementation."
                )
            else:
                self.empty_label.setText(
                    f"Nothing registered under {', '.join(self.search_paths)}. "
                    "An empty registry is a valid state: the project commits no network implementation."
                )
        self.compatibility_label.setText(
            "Not checked here. A network's observation and action size comes from a real environment "
            "reset, which the training process performs. This page does not build a network or run one."
        )
