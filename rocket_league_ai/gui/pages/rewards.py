"""The Rewards page: the reward components the registry finds and the ones configured.

An empty registry is a valid state and the page says so. Whether a configured
component is registered is a real cross-check the page performs; how much each
component contributes to a reward is a training measurement, not something this
page can show.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QWidget

from rocket_league_ai.config.models import RewardConfig
from rocket_league_ai.gui.pages.scaffold import ExperimentSelector, PageScaffold, not_implemented_panel
from rocket_league_ai.gui.services import ExperimentRepository, RewardRegistryService
from rocket_league_ai.gui.widgets.common import card
from rocket_league_ai.rewards.registry import RewardEntry

_REGISTERED_COLUMNS = ("Component", "Category", "Default weight", "Parameters", "Description")
_CONFIGURED_COLUMNS = ("Component", "Weight", "Enabled", "Registered")


class RewardsPage(PageScaffold):
    def __init__(
        self,
        repository: ExperimentRepository | None = None,
        service: RewardRegistryService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Rewards",
            "Reward components found by the reward registry, and the ones the selected experiment configures.",
            parent,
        )
        self.repository = repository if repository is not None else ExperimentRepository("experiments")
        self.service = service if service is not None else RewardRegistryService()
        self.entries: tuple[RewardEntry, ...] = ()
        self.search_paths: tuple[str, ...] = ()
        self.discovery_failed = False
        self.config_error: str | None = None

        self.selector_card, selector_layout = card(
            "Experiment",
            "Search paths and configured components come from the selected experiment's rewards configuration.",
        )
        self.selector = ExperimentSelector(self.repository)
        self.selector.selection_changed.connect(lambda name: self.refresh())
        selector_layout.addWidget(self.selector)
        self.search_paths_label = QLabel("")
        self.search_paths_label.setObjectName("detailCaption")
        self.search_paths_label.setWordWrap(True)
        selector_layout.addWidget(self.search_paths_label)

        self.body.addWidget(self.selector_card)
        self.body.addWidget(self._build_registered_card())
        self.body.addWidget(self._build_configured_card())
        self.body.addWidget(self._build_warning_card())
        self.body.addWidget(
            not_implemented_panel(
                "Editing weights and measuring contributions",
                "Reward weights are edited in the configuration file, not here. How much each component "
                "contributes to a reward is measured while training runs, and this page shows no such number.",
            )
        )
        self.body.addStretch(1)

        self.refresh_requested.connect(self.refresh)
        self.refresh()

    def _build_registered_card(self) -> QWidget:
        frame, layout = card("Registered components", "Every reward component class the registry finds.")
        self.table = QTableWidget(0, len(_REGISTERED_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(_REGISTERED_COLUMNS))
        self._configure_table(self.table)
        layout.addWidget(self.table)

        self.empty_label = QLabel("")
        self.empty_label.setObjectName("detailCaption")
        self.empty_label.setWordWrap(True)
        self.empty_label.setVisible(False)
        layout.addWidget(self.empty_label)
        return frame

    def _build_configured_card(self) -> QWidget:
        frame, layout = card(
            "Configured for this experiment",
            "The components the configuration names, and whether the registry can resolve each one.",
        )
        self.configured_table = QTableWidget(0, len(_CONFIGURED_COLUMNS))
        self.configured_table.setHorizontalHeaderLabels(list(_CONFIGURED_COLUMNS))
        self._configure_table(self.configured_table)
        layout.addWidget(self.configured_table)

        self.configured_empty_label = QLabel("")
        self.configured_empty_label.setObjectName("detailCaption")
        self.configured_empty_label.setWordWrap(True)
        self.configured_empty_label.setVisible(False)
        layout.addWidget(self.configured_empty_label)
        return frame

    def _build_warning_card(self) -> QWidget:
        self.warning_label = QLabel("")
        self.warning_label.setObjectName("warningBanner")
        self.warning_label.setWordWrap(True)
        self.warning_label.setVisible(False)
        return self.warning_label

    @staticmethod
    def _configure_table(table: QTableWidget) -> None:
        vertical_header = table.verticalHeader()
        if vertical_header is not None:
            vertical_header.setVisible(False)
            vertical_header.setDefaultSectionSize(30)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setAlternatingRowColors(True)
        header = table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            for column in range(1, table.columnCount()):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)

    def refresh(self) -> None:
        self.clear_error()
        self.selector.refresh()
        entry = self.selector.current_entry
        if entry is None:
            self.entries = ()
            self.search_paths = ()
            self.search_paths_label.setText(
                "No experiment selected. An experiment's rewards configuration names the search paths."
            )
            self.set_status("No experiment", "warning")
            self._fill_tables(None)
            return
        if entry.error is not None:
            self.entries = ()
            self.search_paths = ()
            self.discovery_failed = False
            self.config_error = entry.error
            self.search_paths_label.setText(str(entry.config_path))
            self.set_status("Configuration error", "danger")
            self.show_error(entry.error)
            self._fill_tables(None)
            return
        self.config_error = None
        config = entry.config
        reward_config = config.rewards if config is not None else None
        self.search_paths = reward_config.search_paths if reward_config is not None else ()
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
            self.set_status(f"{count} component{'s' if count != 1 else ''}", "good")
        self._fill_tables(reward_config)

    def _fill_tables(self, reward_config: RewardConfig | None) -> None:
        self.table.setRowCount(len(self.entries))
        for row, entry in enumerate(self.entries):
            values: tuple[str, ...] = (
                entry.name,
                entry.category,
                _weight(entry.default_weight),
                ", ".join(entry.params) if entry.params else "none",
                entry.description or "—",
            )
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                if column == 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column, item)
        self.table.setFixedHeight(min(38 + max(1, len(self.entries)) * 30 + 4, 240))
        self.empty_label.setVisible(not self.entries)
        if not self.entries:
            if self.discovery_failed:
                self.empty_label.setText(
                    "Discovery failed, so this page cannot say what is registered. The error is shown above."
                )
            elif not self.search_paths:
                self.empty_label.setText(
                    "No search paths are configured for this experiment, so nothing was looked for. "
                    "An empty registry is a valid state."
                )
            else:
                self.empty_label.setText(
                    f"Nothing registered under {', '.join(self.search_paths)}. "
                    "An empty registry is a valid state: the project commits no reward implementation."
                )

        components = reward_config.components if reward_config is not None else ()
        registered = {entry.name for entry in self.entries}
        self.configured_table.setRowCount(len(components))
        for row, component in enumerate(components):
            configured_values: tuple[str, ...] = (
                component.name,
                _weight(component.weight),
                "Yes" if component.enabled else "No",
                _registered_text(component.name, registered, self.discovery_failed),
            )
            for column, text in enumerate(configured_values):
                item = QTableWidgetItem(text)
                if column == 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.configured_table.setItem(row, column, item)
        self.configured_table.setFixedHeight(min(38 + max(1, len(components)) * 30 + 4, 240))
        self.configured_empty_label.setVisible(not components)
        if not components:
            if self.config_error is not None:
                self.configured_empty_label.setText(
                    "The configuration file could not be read, so the configured components are unknown. "
                    "The parse error is shown above."
                )
            else:
                self.configured_empty_label.setText(
                    "This experiment configures no reward components. Training refuses to start until at "
                    "least one component is configured and registered."
                )

        self._update_warning(reward_config, registered)

    def _update_warning(self, reward_config: RewardConfig | None, registered: set[str]) -> None:
        messages: list[str] = []
        if self.discovery_failed:
            # A registry that could not be read says nothing about what is configured.
            reward_config = None
        if reward_config is not None and reward_config.components:
            missing = [
                component.name for component in reward_config.components if component.name not in registered
            ]
            if missing:
                messages.append(
                    "Configured but not registered: "
                    + ", ".join(missing)
                    + ". Training refuses to start while a configured component cannot be resolved."
                )
            if not reward_config.enabled_components():
                messages.append(
                    "Every configured component is disabled, so training would refuse to start."
                )
        self.warning_label.setText("\n".join(messages))
        self.warning_label.setVisible(bool(messages))


def _weight(value: float) -> str:
    """The same rendering on both tables, with the digits the configuration file holds."""
    return format(value, ".12g")


def _registered_text(name: str, registered: set[str], discovery_failed: bool) -> str:
    """Whether the registry resolves a component, or that discovery never got that far."""
    if discovery_failed:
        return "unknown (discovery failed)"
    return "yes" if name in registered else "no"
