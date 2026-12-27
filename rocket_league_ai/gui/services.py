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
from typing import Any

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
    last_activity: datetime | None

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
            last_activity=_last_activity(directory),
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
    """The end of a log file, and exactly how much of the file that is.

    ``total_lines`` counts the lines of the part that was read. When the file is
    larger than the read cap, ``truncated_by_size`` is set and ``size_bytes`` is
    the real file size, so a page can say what it left out without inventing a
    line count for bytes it never read.
    """

    lines: tuple[str, ...]
    total_lines: int
    truncated: bool
    size_bytes: int
    read_bytes: int
    truncated_by_size: bool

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
            resolved = file_path.resolve()
        except OSError as exc:
            raise ServiceError(f"cannot read {file_path}: {exc}") from exc
        if self.root.resolve() not in resolved.parents:
            raise ServiceError(f"cannot read {file_path}: it is outside {self.root}")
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
        truncated_by_size = size > _TAIL_BYTES
        return LogTail(
            lines=tuple(lines[-max_lines:]),
            total_lines=len(lines),
            truncated=len(lines) > max_lines or truncated_by_size,
            size_bytes=size,
            read_bytes=len(raw),
            truncated_by_size=truncated_by_size,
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
                    _distribution_version(distribution),
                    available,
                    "" if available else f"{module_name} cannot be imported here",
                )
            )
        return tuple(items)


def _is_experiment_dir(path: Path) -> bool:
    """An experiment directory is one a run created, not the preset store beside it."""
    return path.is_dir() and path.name != PRESET_DIRECTORY and not path.name.startswith(".")


def _distribution_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _count_files(directory: Path, pattern: str) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for path in directory.glob(pattern) if path.is_file())


def _published_checkpoints(directory: Path) -> int:
    """Count published checkpoints, never an in-flight one.

    Publication writes into ``.tmp-<id>`` and renames the finished directory into
    place, so a published checkpoint is a directory that is not a temporary and
    carries the metadata file a reader validates before using it.
    """
    if not directory.is_dir():
        return 0
    return sum(
        1
        for path in directory.iterdir()
        if path.is_dir()
        and not path.name.startswith(".tmp-")
        and (path / "metadata.json").is_file()
    )


def _last_activity(directory: Path) -> datetime | None:
    """The newest write inside an experiment, not just the frozen configuration file."""
    newest: float | None = None
    for candidate in (
        directory,
        directory / "config.json",
        directory / "checkpoints",
        directory / "logs",
        directory / "metrics",
        directory / "evaluations",
    ):
        try:
            mtime = candidate.stat().st_mtime
        except OSError:
            continue
        newest = mtime if newest is None else max(newest, mtime)
    return None if newest is None else datetime.fromtimestamp(newest)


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


def training_source(
    entry: ExperimentEntry,
    *,
    runs_folder: str | Path | None = None,
    processes: int = 1,
    iterations: int | None = None,
    save_every: int | None = None,
) -> Any:
    """A live dashboard source over one experiment's real training run.

    Nothing is started here: the source owns the worker process it starts, and the
    app decides when a run begins.
    """
    from rocket_league_ai.training.process_source import WorkerProcessSource

    if entry.config is None:
        raise ServiceError(f"{entry.name} has no readable config.json, so it cannot be trained")

    config = entry.config
    runs = Path(runs_folder) if runs_folder is not None else entry.root / "runs"
    target = iterations if iterations is not None else config.training.target_iterations
    return WorkerProcessSource.for_real_run(
        str(entry.config_path),
        runs_folder=str(runs),
        processes=processes,
        iterations=target,
        save_every=save_every,
        experiment_name=entry.name,
        target_iterations=target,
    )
