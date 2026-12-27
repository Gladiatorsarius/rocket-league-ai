"""Checkpoint publication, metadata, validation and retention.

A checkpoint is a directory that either exists complete or does not exist at all:
it is written into a temporary sibling, flushed, and then renamed into place, and
only after that does the LATEST pointer move. Anything reading a published
checkpoint therefore reads a finished one, which is what the observer and the
evaluator depend on.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: The metadata field the other processes read. It is an object, never a bare string.
ARCHITECTURE_FIELDS = ("actor", "critic", "obs_dim", "action_dim", "action_space")

STATE_FILE = "state.pt"
SNAPSHOT_FILE = "snapshot.pt"
METADATA_FILE = "metadata.json"
LATEST_FILE = "LATEST"


class CheckpointError(RuntimeError):
    """A checkpoint that cannot be written, read or trusted."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckpointError(message)


@dataclass(frozen=True)
class Architecture:
    """What a checkpoint was trained as, and what a reader has to match."""

    actor: str
    critic: str
    obs_dim: int
    action_dim: int
    action_space: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor,
            "critic": self.critic,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "action_space": self.action_space,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Architecture:
        _require(
            isinstance(data, dict),
            "metadata architecture must be an object with actor, critic, obs_dim, "
            f"action_dim and action_space, not {type(data).__name__}",
        )
        missing = [name for name in ARCHITECTURE_FIELDS if name not in data]
        _require(not missing, f"metadata architecture is missing {', '.join(missing)}")
        unknown = sorted(set(data) - set(ARCHITECTURE_FIELDS))
        _require(not unknown, f"metadata architecture does not accept {', '.join(unknown)}")
        for name in ("actor", "critic", "action_space"):
            _require(isinstance(data[name], str) and data[name], f"architecture.{name} must be a string")
        for name in ("obs_dim", "action_dim"):
            value = data[name]
            _require(
                isinstance(value, int) and not isinstance(value, bool) and value > 0,
                f"architecture.{name} must be a positive integer",
            )
        return cls(
            actor=data["actor"],
            critic=data["critic"],
            obs_dim=data["obs_dim"],
            action_dim=data["action_dim"],
            action_space=data["action_space"],
        )


@dataclass(frozen=True)
class CheckpointMetadata:
    """Everything needed to identify, resume or evaluate one checkpoint."""

    id: str
    experiment: str
    iteration: int
    environment_steps: int
    architecture: Architecture
    created_at: str = ""
    resumable: bool = True
    config_digest: str = ""
    library_versions: dict[str, str] = field(default_factory=dict)
    is_best: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "experiment": self.experiment,
            "iteration": self.iteration,
            "environment_steps": self.environment_steps,
            "architecture": self.architecture.to_dict(),
            "created_at": self.created_at,
            "resumable": self.resumable,
            "config_digest": self.config_digest,
            "library_versions": dict(self.library_versions),
            "is_best": self.is_best,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Any) -> CheckpointMetadata:
        _require(isinstance(data, dict), "metadata must be a JSON object")
        for name in ("id", "experiment", "iteration", "environment_steps", "architecture"):
            _require(name in data, f"metadata is missing {name}")
        _require(isinstance(data["id"], str) and bool(data["id"]), "metadata id must be a string")
        for name in ("iteration", "environment_steps"):
            value = data[name]
            _require(
                isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                f"metadata {name} must be a non-negative integer",
            )
        return cls(
            id=data["id"],
            experiment=str(data["experiment"]),
            iteration=data["iteration"],
            environment_steps=data["environment_steps"],
            architecture=Architecture.from_dict(data["architecture"]),
            created_at=str(data.get("created_at", "")),
            resumable=bool(data.get("resumable", True)),
            config_digest=str(data.get("config_digest", "")),
            library_versions=dict(data.get("library_versions", {})),
            is_best=bool(data.get("is_best", False)),
            notes=str(data.get("notes", "")),
        )


class CheckpointManager:
    """Publishes, lists, validates and prunes checkpoints in one experiment."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    # -- reading ---------------------------------------------------------
    def path(self, checkpoint_id: str) -> Path:
        _require(self._safe(checkpoint_id), f"checkpoint id {checkpoint_id!r} is not a plain name")
        return self.root / checkpoint_id

    def ids(self) -> tuple[str, ...]:
        if not self.root.is_dir():
            return ()
        published = [
            entry.name
            for entry in self.root.iterdir()
            if entry.is_dir() and not entry.name.startswith(".") and (entry / METADATA_FILE).is_file()
        ]
        return tuple(sorted(published, key=self._sort_key, reverse=True))

    def latest_id(self) -> str | None:
        latest = self.root / LATEST_FILE
        if not latest.is_file():
            return None
        try:
            value = latest.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise CheckpointError(f"cannot read {latest}: {exc}") from exc
        return value or None

    def load_metadata(self, checkpoint_id: str) -> CheckpointMetadata:
        path = self.path(checkpoint_id) / METADATA_FILE
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise CheckpointError(f"checkpoint {checkpoint_id!r} has no readable metadata: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise CheckpointError(f"checkpoint {checkpoint_id!r} has broken metadata: {exc}") from exc
        metadata = CheckpointMetadata.from_dict(data)
        _require(
            metadata.id == checkpoint_id,
            f"checkpoint {checkpoint_id!r} contains metadata for {metadata.id!r}",
        )
        return metadata

    def best_id(self) -> str | None:
        for checkpoint_id in self.ids():
            if self.load_metadata(checkpoint_id).is_best:
                return checkpoint_id
        return None

    # -- writing ---------------------------------------------------------
    def publish(
        self,
        metadata: CheckpointMetadata,
        state: dict[str, Any],
        snapshot: dict[str, Any],
    ) -> Path:
        """Write one checkpoint completely, then make it visible."""
        _require(self._safe(metadata.id), f"checkpoint id {metadata.id!r} is not a plain name")
        final_path = self.root / metadata.id
        _require(not final_path.exists(), f"checkpoint {metadata.id!r} already exists")
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.root / f".tmp-{metadata.id}"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir()
        try:
            torch = _torch()
            torch.save(state, temporary / STATE_FILE)
            torch.save(snapshot, temporary / SNAPSHOT_FILE)
            (temporary / METADATA_FILE).write_text(
                json.dumps(metadata.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            for name in (STATE_FILE, SNAPSHOT_FILE, METADATA_FILE):
                _fsync(temporary / name)
            os.replace(temporary, final_path)
            _fsync_dir(self.root)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        self._write_latest(metadata.id)
        return final_path

    def mark_best(self, checkpoint_id: str, best: bool = True) -> CheckpointMetadata:
        metadata = self.load_metadata(checkpoint_id)
        updated = CheckpointMetadata(
            id=metadata.id,
            experiment=metadata.experiment,
            iteration=metadata.iteration,
            environment_steps=metadata.environment_steps,
            architecture=metadata.architecture,
            created_at=metadata.created_at,
            resumable=metadata.resumable,
            config_digest=metadata.config_digest,
            library_versions=metadata.library_versions,
            is_best=best,
            notes=metadata.notes,
        )
        path = self.path(checkpoint_id) / METADATA_FILE
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(updated.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)
        return updated

    def prune(self, keep_latest: int) -> tuple[str, ...]:
        """Delete all but the newest ``keep_latest`` checkpoints and the best one."""
        _require(keep_latest >= 0, "keep_latest must not be negative")
        keep = set(self.ids()[:keep_latest])
        best = self.best_id()
        if best is not None:
            keep.add(best)
        deleted: list[str] = []
        for checkpoint_id in self.ids():
            if checkpoint_id in keep:
                continue
            shutil.rmtree(self.path(checkpoint_id))
            deleted.append(checkpoint_id)
        return tuple(deleted)

    def validate(self, checkpoint_id: str, expected: Architecture | None = None) -> CheckpointMetadata:
        """Check that a checkpoint is complete and matches what the reader needs."""
        metadata = self.load_metadata(checkpoint_id)
        directory = self.path(checkpoint_id)
        for name in (STATE_FILE, SNAPSHOT_FILE):
            file_path = directory / name
            _require(file_path.is_file(), f"checkpoint {checkpoint_id!r} is missing {name}")
            _require(file_path.stat().st_size > 0, f"checkpoint {checkpoint_id!r} has an empty {name}")
        if expected is not None:
            problems = []
            if metadata.architecture.actor != expected.actor:
                problems.append(f"actor {metadata.architecture.actor!r} != {expected.actor!r}")
            if metadata.architecture.critic != expected.critic:
                problems.append(f"critic {metadata.architecture.critic!r} != {expected.critic!r}")
            if metadata.architecture.obs_dim != expected.obs_dim:
                problems.append(f"obs_dim {metadata.architecture.obs_dim} != {expected.obs_dim}")
            if metadata.architecture.action_dim != expected.action_dim:
                problems.append(f"action_dim {metadata.architecture.action_dim} != {expected.action_dim}")
            if metadata.architecture.action_space != expected.action_space:
                problems.append(
                    f"action_space {metadata.architecture.action_space!r} != {expected.action_space!r}"
                )
            _require(
                not problems,
                f"checkpoint {checkpoint_id!r} does not match this reader: {'; '.join(problems)}",
            )
        return metadata

    def load_snapshot(self, checkpoint_id: str) -> dict[str, Any]:
        """Load the inference-only weights, never the optimiser state."""
        path = self.path(checkpoint_id) / SNAPSHOT_FILE
        try:
            return _torch().load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise CheckpointError(f"cannot load snapshot of {checkpoint_id!r}: {exc}") from exc

    # -- internals -------------------------------------------------------
    @staticmethod
    def _safe(checkpoint_id: str) -> bool:
        return bool(checkpoint_id) and checkpoint_id not in (".", "..") and not set(checkpoint_id) & set("/\\")

    def _sort_key(self, checkpoint_id: str) -> tuple[int, str]:
        try:
            iteration = self.load_metadata(checkpoint_id).iteration
        except CheckpointError:
            iteration = 0
        return (iteration, checkpoint_id)

    def _write_latest(self, checkpoint_id: str) -> None:
        latest = self.root / LATEST_FILE
        temporary = self.root / f".{LATEST_FILE}.tmp"
        temporary.write_text(checkpoint_id + "\n", encoding="utf-8")
        _fsync(temporary)
        os.replace(temporary, latest)


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise CheckpointError(f"torch is needed to read or write checkpoints: {exc}") from exc
    return torch


def _fsync(path: Path) -> None:
    with open(path, "rb") as handle:
        os.fsync(handle.fileno())


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def new_metadata(
    checkpoint_id: str,
    experiment: str,
    iteration: int,
    environment_steps: int,
    architecture: Architecture,
    **extra: Any,
) -> CheckpointMetadata:
    """Build metadata with a timestamp, so callers do not invent one."""
    return CheckpointMetadata(
        id=checkpoint_id,
        experiment=experiment,
        iteration=iteration,
        environment_steps=environment_steps,
        architecture=architecture,
        created_at=datetime.now(UTC).isoformat(timespec="microseconds"),
        **extra,
    )
