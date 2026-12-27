"""Read-only services the data pages are given instead of reaching for the disk themselves.

Every page takes one of these objects, never a process handle and never a raw
path it resolves on its own, so a page can be exercised against a temporary
directory in tests. Nothing in this module writes: it reads experiments,
configurations, presets, logs and the state of the installed libraries.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rocket_league_ai.ai.registry import DiscoveryError, NetworkEntry, discover_networks
from rocket_league_ai.config.io import ConfigError, load_config
from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.rewards.registry import RewardEntry, discover_rewards

#: Presets live beside the experiments and are not experiments themselves.
PRESET_DIRECTORY = "presets"

#: How much of a log file the page reads at most.
_TAIL_BYTES = 4 * 1024 * 1024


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


@dataclass(frozen=True)
class LogFile:
    experiment: str
    path: Path
    size_bytes: int
    modified_at: datetime

    @property
    def display_name(self) -> str:
        return self.path.name


@dataclass(frozen=True)
class LogTail:
    """The end of a log file, and how much of the file that is."""

    lines: tuple[str, ...]
    total_lines: int
    truncated: bool

    @property
    def shown_lines(self) -> int:
        return len(self.lines)


@dataclass(frozen=True)
class Diagnostic:
    """One thing the GUI checked about its own environment."""

    name: str
    version: str
    available: bool
    detail: str = ""


class LogService:
    """Log files on disk and the environment the GUI is running in."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def logs(self) -> tuple[LogFile, ...]:
        """Every ``*.log`` under ``<root>/<experiment>/logs``, newest first."""
        if not self.root.is_dir():
            return ()
        found: list[LogFile] = []
        for experiment in sorted(path for path in self.root.iterdir() if path.is_dir()):
            directory = experiment / "logs"
            if not directory.is_dir():
                continue
            for path in directory.glob("*.log"):
                if not path.is_file():
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                found.append(
                    LogFile(
                        experiment=experiment.name,
                        path=path,
                        size_bytes=stat.st_size,
                        modified_at=datetime.fromtimestamp(stat.st_mtime),
                    )
                )
        return tuple(sorted(found, key=lambda log: log.modified_at, reverse=True))

    def tail(self, path: str | Path, max_lines: int = 400) -> LogTail:
        """The last ``max_lines`` lines of a log file, with its real line count.

        A log larger than ``_TAIL_BYTES`` is read from its end, so a run that has
        been going for days cannot make the page read gigabytes into memory. The
        line count then covers the part that was read, which is why ``truncated``
        is always true in that case.
        """
        file_path = Path(path)
        try:
            size = file_path.stat().st_size
            with file_path.open("rb") as handle:
                if size > _TAIL_BYTES:
                    handle.seek(size - _TAIL_BYTES)
                    raw = handle.read()
                    raw = raw.split(b"\n", 1)[-1]
                else:
                    raw = handle.read()
        except OSError as exc:
            raise ServiceError(f"cannot read {file_path}: {exc}") from exc
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        truncated = len(lines) > max_lines or size > _TAIL_BYTES
        return LogTail(
            lines=tuple(lines[-max_lines:]),
            total_lines=len(lines),
            truncated=truncated,
        )

    def diagnostics(self) -> tuple[Diagnostic, ...]:
        """Versions and availability of the pieces the GUI depends on."""
        items = [
            Diagnostic("Python", platform.python_version(), True, sys.executable),
            Diagnostic("Platform", platform.platform(), True),
        ]
        for module_name, distribution in (
            ("PyQt6", "pyqt6"),
            ("torch", "torch"),
            ("rlgym", "rlgym"),
            ("rlgym_learn", "rlgym-learn"),
            ("rlgym_learn_algos", "rlgym-learn-algos"),
            ("RocketSim", "rocketsim"),
            ("rlbot", "rlbot"),
            ("rlviser_py", "rlviser-py"),
        ):
            available = importlib.util.find_spec(module_name) is not None
            items.append(
                Diagnostic(
                    module_name,
                    _distribution_version(distribution) if available else "not installed",
                    available,
                    "" if available else f"the {distribution} package is not installed",
                )
            )
        return tuple(items)


def _is_experiment_dir(path: Path) -> bool:
    """An experiment directory is one a run created, not the preset store beside it."""
    return path.is_dir() and not path.name.startswith((".", PRESET_DIRECTORY))


def _distribution_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "version unknown"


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


class NetworkRegistryService:
    """Discovery of Actor and Critic implementations, as the registry reports it."""

    def discover(self, search_paths: tuple[str, ...]) -> tuple[tuple[NetworkEntry, ...], str | None]:
        """Return the discovered networks, or the error that stopped discovery."""
        try:
            return discover_networks(search_paths), None
        except DiscoveryError as exc:
            return (), str(exc)


class RewardRegistryService:
    """Discovery of reward components, as the registry reports it."""

    def discover(self, search_paths: tuple[str, ...]) -> tuple[tuple[RewardEntry, ...], str | None]:
        """Return the discovered components, or the error that stopped discovery."""
        try:
            return discover_rewards(search_paths), None
        except DiscoveryError as exc:
            return (), str(exc)
