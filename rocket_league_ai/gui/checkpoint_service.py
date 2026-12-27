"""Checkpoint service: the published checkpoints of one experiment, as the manager sees them.

Every row is validated through ``CheckpointManager`` before it is shown, so a
half-written or mismatched checkpoint is reported instead of listed as usable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rocket_league_ai.training.checkpoints import CheckpointError, CheckpointManager, CheckpointMetadata


@dataclass(frozen=True)
class CheckpointRow:
    """One published checkpoint directory."""

    id: str
    metadata: CheckpointMetadata | None
    problem: str | None
    size_bytes: int

    @property
    def valid(self) -> bool:
        return self.metadata is not None and self.problem is None


@dataclass(frozen=True)
class CheckpointView:
    """Everything the page shows for one experiment."""

    root: Path
    latest_id: str | None = None
    rows: tuple[CheckpointRow, ...] = ()
    error: str | None = None


class CheckpointService:
    """Reads ``<root>/<experiment>/checkpoints`` through the checkpoint manager."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def load(self, experiment: str) -> CheckpointView:
        directory = self.root / experiment / "checkpoints"
        manager = CheckpointManager(directory)
        try:
            latest_id = manager.latest_id()
        except CheckpointError as exc:
            return CheckpointView(root=directory, error=str(exc))
        rows: list[CheckpointRow] = []
        for checkpoint_id in manager.ids():
            rows.append(_row(manager, checkpoint_id))
        return CheckpointView(root=directory, latest_id=latest_id, rows=tuple(rows))


def _row(manager: CheckpointManager, checkpoint_id: str) -> CheckpointRow:
    """Read one checkpoint, keeping whatever metadata was readable even if it does not validate.

    A checkpoint that is published but incomplete still says which iteration it
    belongs to; the row carries both the metadata and the reason it is not usable.
    """
    size = _directory_size(manager.path(checkpoint_id))
    metadata: CheckpointMetadata | None = None
    problem: str | None = None
    try:
        metadata = manager.load_metadata(checkpoint_id)
    except CheckpointError as exc:
        problem = str(exc)
    if metadata is not None:
        try:
            metadata = manager.validate(checkpoint_id)
        except CheckpointError as exc:
            problem = str(exc)
    return CheckpointRow(id=checkpoint_id, metadata=metadata, problem=problem, size_bytes=size)


def _directory_size(directory: Path) -> int:
    total = 0
    for path in directory.glob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total
