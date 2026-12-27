"""The Configuration page: the frozen configuration an experiment run reads.

It shows what the file says and what the configuration model objects to. Editing
from the GUI is not implemented in this milestone, and the page says so instead
of offering fields that would not be saved.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QWidget

from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.config.presets import PRESET_TYPES, PresetStore
from rocket_league_ai.gui.pages.scaffold import PageScaffold, not_implemented_panel
from rocket_league_ai.gui.services import ExperimentEntry, ExperimentRepository
from rocket_league_ai.gui.widgets.common import DetailGrid, StatusBadge, card, divider, eyebrow

_SECTIONS = (
    ("environment", "Environment", "How the RLGym environment is assembled."),
    ("training", "Training", "Learner settings. PPO parameters stay with the training code."),
    ("rewards", "Rewards", "Which reward components are configured, and where they are found."),
    ("networks", "Networks", "The discovered actor and critic implementations, by registry key."),
    ("checkpoints", "Checkpoints", "How often a checkpoint is written and how many are kept."),
    ("evaluation", "Evaluation", "Fixed evaluation settings, separate from training metrics."),
    ("observer", "Observer", "Playback settings for watching a published snapshot."),
)


def format_value(value: Any) -> str:
    """Render a configuration value the way the file states it."""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if value is None:
        return "not set"
    if isinstance(value, float):
        return format(value, ".12g")
    if isinstance(value, dict):
        if not value:
            return "none"
        return ", ".join(f"{key}={format_value(item)}" for key, item in value.items())
    if isinstance(value, (tuple, list)):
        if not value:
            return "none"
        return ", ".join(format_value(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        items = [(field.name, getattr(value, field.name)) for field in fields(value)]
        if not items:
            return "none"
        return ", ".join(f"{name}={format_value(item)}" for name, item in items)
    return str(value)


def _section_values(section: Any) -> dict[str, str]:
    values: dict[str, str] = {}
    for field in fields(section):
        values[field.name] = format_value(getattr(section, field.name))
    return values


def _caption(field_name: str) -> str:
    return field_name.replace("_", " ").capitalize()


class ConfigurationPage(PageScaffold):
    def __init__(
        self,
        repository: ExperimentRepository | None = None,
        presets: PresetStore | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Configuration",
            "The configuration file an experiment run reads. Values come from the file on disk; "
            "nothing on this page is invented.",
            parent,
        )
        self.repository = repository if repository is not None else ExperimentRepository("experiments")
        self.presets = presets if presets is not None else PresetStore(self.repository.root / "presets")
        self.entry: ExperimentEntry | None = None
        self._grids: dict[str, DetailGrid] = {}

        self.body.addWidget(self._build_picker())
        self.body.addWidget(self._build_summary_card())
        self.body.addWidget(self._build_validation_card())
        for key, title, subtitle in _SECTIONS:
            self.body.addWidget(self._build_section_card(key, title, subtitle))
        self.body.addWidget(self._build_presets_card())
        self.body.addWidget(
            not_implemented_panel(
                "Editing configuration",
                "This page reads the configuration an experiment run uses. Changing it here is not "
                "implemented in this milestone: the file on disk stays the source of truth.",
            )
        )
        self.body.addStretch(1)

        self.refresh_requested.connect(self.refresh)
        self.refresh()

    def _build_picker(self) -> QWidget:
        frame, layout = card(
            "Experiment file",
            "Choose an experiment directory under the experiments root.",
        )
        row = QHBoxLayout()
        row.setSpacing(8)
        self.experiment_picker = QComboBox()
        self.experiment_picker.setMinimumWidth(240)
        self.experiment_picker.currentTextChanged.connect(lambda text: self.select_experiment(text))
        self.path_label = QLabel("")
        self.path_label.setObjectName("detailCaption")
        self.path_label.setWordWrap(True)
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.experiment_picker)
        row.addWidget(self.path_label, 1)
        layout.addLayout(row)
        return frame

    def _build_summary_card(self) -> QWidget:
        frame, layout = card("Experiment", "What the configuration file says about this experiment.")
        self.summary_grid = DetailGrid(
            {
                "name": "Name",
                "description": "Description",
                "file": "Configuration file",
                "state": "File state",
            },
            caption_width=140,
        )
        layout.addWidget(self.summary_grid)
        self.summary_badge = StatusBadge("Not loaded", "neutral")
        layout.addWidget(self.summary_badge, 0, Qt.AlignmentFlag.AlignLeft)
        return frame

    def _build_validation_card(self) -> QWidget:
        frame, layout = card(
            "Validation",
            "Problems the configuration model reports for these values.",
        )
        layout.addWidget(eyebrow("CONFIGURATION MODEL"))
        self.validation_label = QLabel("")
        self.validation_label.setObjectName("detailValue")
        self.validation_label.setWordWrap(True)
        layout.addWidget(self.validation_label)
        layout.addWidget(divider())
        self.validation_detail = QLabel("")
        self.validation_detail.setObjectName("detailCaption")
        self.validation_detail.setWordWrap(True)
        layout.addWidget(self.validation_detail)
        return frame

    def _build_section_card(self, key: str, title: str, subtitle: str) -> QWidget:
        frame, layout = card(title, subtitle)
        captions = {field_name: _caption(field_name) for field_name in self._section_fields(key)}
        grid = DetailGrid(captions, caption_width=170)
        self._grids[key] = grid
        layout.addWidget(grid)
        return frame

    def _section_fields(self, key: str) -> tuple[str, ...]:
        config = ExperimentConfig(name="fields")
        section = getattr(config, key)
        return tuple(field.name for field in fields(section))

    def _build_presets_card(self) -> QWidget:
        frame, layout = card(
            "Presets",
            "Stored presets found next to the experiments. Presets are read, not edited, in this milestone.",
        )
        self.preset_labels: dict[str, QLabel] = {}
        for kind in PRESET_TYPES:
            row = QHBoxLayout()
            row.setSpacing(10)
            caption = QLabel(kind.capitalize())
            caption.setObjectName("detailCaption")
            caption.setMinimumWidth(140)
            value = QLabel("—")
            value.setObjectName("detailValue")
            value.setWordWrap(True)
            row.addWidget(caption)
            row.addWidget(value, 1)
            layout.addLayout(row)
            self.preset_labels[kind] = value
        return frame

    def refresh(self) -> None:
        try:
            entries = self.repository.entries()
        except OSError as exc:
            self._show_failure(str(exc))
            return
        self.clear_error()
        names = [entry.name for entry in entries]
        previous = self.experiment_picker.currentText()
        self.experiment_picker.blockSignals(True)
        self.experiment_picker.clear()
        self.experiment_picker.addItems(names)
        if previous in names:
            self.experiment_picker.setCurrentText(previous)
        self.experiment_picker.blockSignals(False)

        if not self.repository.exists:
            self.entry = None
            self._clear_configuration()
            self.set_status("No experiments directory", "warning")
            self.path_label.setText(f"Checked {self.repository.root}: the directory does not exist.")
            self.summary_grid.set_values(
                {
                    "name": "No experiment available",
                    "description": "—",
                    "file": "—",
                    "state": f"{self.repository.root} does not exist",
                }
            )
            self.summary_badge.set_status("Unavailable", "warning")
            self._show_presets()
            return

        if not names:
            self.entry = None
            self._clear_configuration()
            self.set_status("No experiments found", "warning")
            self.path_label.setText(f"No experiment directories under {self.repository.root}.")
            self.summary_grid.set_values(
                {
                    "name": "No experiment available",
                    "description": "—",
                    "file": "—",
                    "state": "no experiment directories found",
                }
            )
            self.summary_badge.set_status("Unavailable", "warning")
            self._show_presets()
            return

        # The entries are already parsed; selecting from the picker would parse them again.
        name = self.experiment_picker.currentText()
        entry = next((candidate for candidate in entries if candidate.name == name), None)
        self.entry = entry
        if entry is None:
            self._clear_configuration()
            self.set_status("No experiment selected", "warning")
            self.summary_badge.set_status("Not loaded", "neutral")
            self.path_label.setText("No experiment selected.")
        else:
            self._apply_entry(entry)
        self._show_presets()

    def select_experiment(self, name: str) -> None:
        """Load one experiment directory by name."""
        if name != self.experiment_picker.currentText():
            self.experiment_picker.blockSignals(True)
            self.experiment_picker.setCurrentText(name)
            self.experiment_picker.blockSignals(False)
        entry = self.repository.entry(name) if name else None
        self.entry = entry
        if entry is None:
            self._clear_configuration()
            self.set_status("No experiment selected", "warning")
            self.summary_badge.set_status("Not loaded", "neutral")
            self.path_label.setText("No experiment selected.")
            return
        self._apply_entry(entry)

    def _apply_entry(self, entry: ExperimentEntry) -> None:
        self.clear_error()
        self.path_label.setText(str(entry.config_path))
        if entry.error is not None:
            self._clear_configuration()
            self.set_status("Configuration error", "danger")
            self.summary_grid.set_values(
                {
                    "name": entry.name,
                    "description": "—",
                    "file": str(entry.config_path),
                    "state": "could not be read",
                }
            )
            self.summary_badge.set_status("Unreadable", "danger")
            self.validation_label.setText("The configuration file could not be read.")
            self.validation_detail.setText(entry.error)
            self.show_error(entry.error)
            return
        if entry.config is None:
            self._clear_configuration()
            self.set_status("No configuration file", "warning")
            self.summary_grid.set_values(
                {
                    "name": entry.name,
                    "description": "—",
                    "file": str(entry.config_path),
                    "state": "config.json is missing",
                }
            )
            self.summary_badge.set_status("Not created yet", "warning")
            self.validation_label.setText("This experiment directory has no config.json yet.")
            self.validation_detail.setText(
                "A run writes the configuration file when it creates the experiment layout."
            )
            return
        self._show_config(entry, entry.config)

    def _show_config(self, entry: ExperimentEntry, config: ExperimentConfig) -> None:
        issues = config.issues()
        self.summary_grid.set_values(
            {
                "name": config.name,
                "description": config.description or "not set",
                "file": str(entry.config_path),
                "state": "read from disk",
            }
        )
        if issues:
            self.summary_badge.set_status(f"{len(issues)} problem{'s' if len(issues) != 1 else ''}", "danger")
            self.set_status("Configuration problems", "danger")
            self.validation_label.setText(
                f"The configuration model reports {len(issues)} problem"
                f"{'s' if len(issues) != 1 else ''} for this file:"
            )
            self.validation_detail.setText("\n".join(f"· {issue}" for issue in issues))
        else:
            self.summary_badge.set_status("Valid", "good")
            self.set_status("Configuration loaded", "good")
            self.validation_label.setText("The configuration model reports no problems for this file.")
            self.validation_detail.setText(
                "This is the model's own check of the values, not a check that a run will succeed."
            )
        for key in self._grids:
            section = getattr(config, key)
            self._grids[key].set_values(_section_values(section))

    def _show_presets(self) -> None:
        for kind, label in self.preset_labels.items():
            presets = self.presets.list(kind)
            label.setText(", ".join(preset.name for preset in presets) if presets else "none stored")

    def _clear_configuration(self) -> None:
        for grid in self._grids.values():
            grid.set_values(dict.fromkeys(grid.values, "—"))
        self.validation_label.setText("No configuration loaded.")
        self.validation_detail.setText("")

    def _show_failure(self, message: str) -> None:
        self.set_status("Could not read experiments", "danger")
        self.entry = None
        self._clear_configuration()
        self.summary_badge.set_status("Unavailable", "warning")
        self.show_error(message)
