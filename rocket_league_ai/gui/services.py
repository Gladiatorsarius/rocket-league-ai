"""Read-only services the data pages are given instead of reaching for the disk themselves.

Every page takes one of these objects, never a process handle and never a raw
path it resolves on its own, so a page can be exercised against a temporary
directory in tests. Nothing in this module writes: it reads experiments,
configurations, presets, logs and the state of the installed libraries.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rocket_league_ai.config.io import ConfigError, load_config
from rocket_league_ai.config.models import ExperimentConfig

#: Presets live beside the experiments and are not experiments themselves.
PRESET_DIRECTORY = "presets"

class ServiceError(RuntimeError):
    """A read the page asked for that cannot be answered."""


@dataclass(frozen=True)
class ExperimentEntry:
    """One experiment directory and what could be read from it."""

    name: str
    root: Path
    config_path: Path
    config: ExperimentConfig | None
    error: str | None
    checkpoint_count: int
    log_count: int
    modified_at: datetime | None

    @property
    def has_config(self) -> bool:
        return self.config is not None

    @property
    def issue_count(self) -> int:
        if self.config is None:
            return 0
        return len(self.config.issues())


class ExperimentRepository:
    """The experiments directory: what is in it and what each experiment says."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    @property
    def exists(self) -> bool:
        return self.root.is_dir()

    def entries(self) -> tuple[ExperimentEntry, ...]:
        if not self.root.is_dir():
            return ()
        entries: list[ExperimentEntry] = []
        for directory in sorted(path for path in self.root.iterdir() if _is_experiment_dir(path)):
            entries.append(self._entry(directory))
        return tuple(entries)

    def entry(self, name: str) -> ExperimentEntry | None:
        for entry in self.entries():
            if entry.name == name:
                return entry
        return None

    def _entry(self, directory: Path) -> ExperimentEntry:
        config_path = directory / "config.json"
        config: ExperimentConfig | None = None
        error: str | None = None
        if config_path.is_file():
            try:
                config = load_config(config_path)
            except ConfigError as exc:
                error = str(exc)
        return ExperimentEntry(
            name=directory.name,
            root=directory,
            config_path=config_path,
            config=config,
            error=error,
            checkpoint_count=_published_checkpoints(directory / "checkpoints"),
            log_count=_count_files(directory / "logs", "*.log"),
            modified_at=_modified(config_path if config_path.exists() else directory),
        )


def _is_experiment_dir(path: Path) -> bool:
    """An experiment directory is one a run created, not the preset store beside it."""
    return path.is_dir() and not path.name.startswith((".", PRESET_DIRECTORY))


def _count_files(directory: Path, pattern: str) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for path in directory.glob(pattern) if path.is_file())


def _published_checkpoints(directory: Path) -> int:
    """Count published checkpoint directories, ignoring in-flight publication."""
    if not directory.is_dir():
        return 0
    return sum(
        1
        for path in directory.iterdir()
        if path.is_dir() and not path.name.startswith(".tmp-")
    )


def _modified(path: Path) -> datetime | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        return None
