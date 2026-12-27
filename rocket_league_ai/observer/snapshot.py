"""Read-only access to published checkpoints.

Training publishes a checkpoint by writing ``checkpoints/.tmp-<id>``, fsyncing it
and renaming it into ``checkpoints/<id>`` before replacing ``LATEST``. A reader
therefore only ever opens a complete, published directory: a directory whose name
starts with ``.tmp-`` is never read, and nothing here writes, renames or deletes
anything.

The observer and the evaluation path read ``snapshot.pt`` (inference weights).
``state.pt`` belongs to training and is deliberately not opened from here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

CHECKPOINTS_DIRNAME = "checkpoints"
LATEST_FILE = "LATEST"
METADATA_FILE = "metadata.json"
SNAPSHOT_FILE = "snapshot.pt"
STATE_FILE = "state.pt"
TEMP_PREFIX = ".tmp-"

#: Every published checkpoint carries these fields; a missing one is an error.
METADATA_FIELDS = (
    "id",
    "experiment",
    "iteration",
    "environment_steps",
    "architecture",
    "created_at",
    "resumable",
    "config_digest",
    "library_versions",
)


class CheckpointError(RuntimeError):
    """A published checkpoint that cannot be read or does not hold what it claims."""


@dataclass(frozen=True)
class CheckpointMetadata:
    """The validated contents of one published checkpoint's ``metadata.json``."""

    id: str
    experiment: str
    iteration: int
    environment_steps: int
    #: A human-readable description of the architecture the checkpoint was built for.
    architecture: str
    created_at: datetime
    resumable: bool
    config_digest: str
    library_versions: dict[str, str]
    directory: Path
    #: The actor the checkpoint was trained with, when it records one.
    actor: str | None = None
    #: The dimensions recorded with the checkpoint, when it records them.
    obs_dim: int | None = None
    action_dim: int | None = None
    action_space: str | None = None

    @property
    def snapshot_path(self) -> Path:
        return self.directory / SNAPSHOT_FILE

    def describe(self) -> str:
        return f"{self.id} · iteration {self.iteration:,} · {self.architecture}"


def checkpoints_directory(experiment_root: str | Path) -> Path:
    """The checkpoint directory of one experiment directory."""
    return Path(experiment_root) / CHECKPOINTS_DIRNAME


def list_published(checkpoints: Path) -> tuple[str, ...]:
    """Ids of the checkpoints a reader may open, newest first by name."""
    if not checkpoints.is_dir():
        return ()
    published: list[str] = []
    for entry in checkpoints.iterdir():
        if not entry.is_dir() or entry.name.startswith(TEMP_PREFIX):
            continue
        if not (entry / METADATA_FILE).is_file():
            # A directory without metadata was never published as a checkpoint.
            continue
        published.append(entry.name)
    return tuple(sorted(published))


def _is_plain_name(identifier: str) -> bool:
    """A checkpoint id is one directory name: no separators, no parents, no drive."""
    return bool(identifier.strip()) and identifier == Path(identifier).name and identifier not in (".", "..")


def read_latest_id(checkpoints: Path) -> str | None:
    """The id named in ``LATEST``, or ``None`` when no checkpoint was published."""
    latest_path = checkpoints / LATEST_FILE
    if not latest_path.is_file():
        return None
    try:
        value = latest_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise CheckpointError(f"cannot read {latest_path}: {exc}") from exc
    return value or None


def _require_field(data: dict[str, Any], field: str, path: Path) -> Any:
    if field not in data:
        needed = ", ".join(METADATA_FIELDS)
        raise CheckpointError(f"{path} has no {field!r} field; a published checkpoint needs {needed}")
    return data[field]


def _as_count(value: Any, field: str, path: Path) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CheckpointError(f"{path}: {field} must be a non-negative integer, not {value!r}")
    return value


def _as_text(value: Any, field: str, path: Path) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CheckpointError(f"{path}: {field} must be a non-empty string, not {value!r}")
    return value


def _read_architecture(
    value: Any, path: Path
) -> tuple[str, str | None, int | None, int | None, str | None]:
    """The architecture as a description plus the dimensions it records.

    The contract publishes ``architecture`` as an object naming the actor, the
    critic and the dimensions the checkpoint was built for. An older plain string
    is accepted too, because it still describes the same checkpoint honestly.
    """
    if isinstance(value, str):
        return _as_text(value, "architecture", path), None, None, None, None
    if not isinstance(value, dict):
        raise CheckpointError(f"{path}: architecture must be a description or an object")
    actor = value.get("actor")
    critic = value.get("critic")
    if actor is not None and not isinstance(actor, str):
        raise CheckpointError(f"{path}: architecture.actor must be a string or null")
    if critic is not None and not isinstance(critic, str):
        raise CheckpointError(f"{path}: architecture.critic must be a string or null")
    obs_dim = value.get("obs_dim")
    action_dim = value.get("action_dim")
    action_space = value.get("action_space")
    if obs_dim is not None:
        obs_dim = _as_count(obs_dim, "architecture.obs_dim", path)
    if action_dim is not None:
        action_dim = _as_count(action_dim, "architecture.action_dim", path)
    if action_space is not None and not isinstance(action_space, str):
        raise CheckpointError(f"{path}: architecture.action_space must be a string")
    parts = [part for part in (actor or "actor not named", critic and f"critic {critic}") if part]
    if obs_dim is not None and action_dim is not None:
        parts.append(f"obs {obs_dim}, action {action_dim}")
    if action_space:
        parts.append(action_space)
    return ", ".join(parts), actor, obs_dim, action_dim, action_space


def read_metadata(directory: str | Path, *, experiment: str | None = None) -> CheckpointMetadata:
    """Validate one published checkpoint's metadata before anything is built from it."""
    path = Path(directory)
    if path.name.startswith(TEMP_PREFIX):
        raise CheckpointError(
            f"{path} is still being written (its name starts with {TEMP_PREFIX!r}); "
            "only published checkpoints can be read"
        )
    if not path.is_dir():
        raise CheckpointError(f"checkpoint directory {path} does not exist")
    metadata_path = path / METADATA_FILE
    if not metadata_path.is_file():
        raise CheckpointError(f"{path} is not a published checkpoint: {METADATA_FILE} is missing")
    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CheckpointError(f"cannot read {metadata_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"cannot parse {metadata_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CheckpointError(f"{metadata_path} must hold a JSON object")

    identifier = _as_text(_require_field(data, "id", metadata_path), "id", metadata_path)
    if identifier != path.name:
        raise CheckpointError(
            f"{metadata_path} names checkpoint {identifier!r} but lives in {path.name!r}; "
            "the directory name and the metadata must agree"
        )
    name = _as_text(_require_field(data, "experiment", metadata_path), "experiment", metadata_path)
    if experiment is not None and name != experiment:
        raise CheckpointError(
            f"checkpoint {identifier!r} belongs to experiment {name!r}, not {experiment!r}"
        )
    iteration = _as_count(_require_field(data, "iteration", metadata_path), "iteration", metadata_path)
    environment_steps = _as_count(
        _require_field(data, "environment_steps", metadata_path), "environment_steps", metadata_path
    )
    architecture, actor, obs_dim, action_dim, action_space = _read_architecture(
        _require_field(data, "architecture", metadata_path), metadata_path
    )
    created_raw = _as_text(_require_field(data, "created_at", metadata_path), "created_at", metadata_path)
    try:
        created_at = datetime.fromisoformat(created_raw)
    except ValueError as exc:
        raise CheckpointError(f"{metadata_path}: created_at {created_raw!r} is not an ISO-8601 timestamp") from exc
    resumable = _require_field(data, "resumable", metadata_path)
    if not isinstance(resumable, bool):
        raise CheckpointError(f"{metadata_path}: resumable must be true or false, not {resumable!r}")
    config_digest = _as_text(
        _require_field(data, "config_digest", metadata_path), "config_digest", metadata_path
    )
    library_versions = _require_field(data, "library_versions", metadata_path)
    if not isinstance(library_versions, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in library_versions.items()
    ):
        raise CheckpointError(f"{metadata_path}: library_versions must map library names to version strings")

    snapshot_path = path / SNAPSHOT_FILE
    if not snapshot_path.is_file():
        raise CheckpointError(
            f"checkpoint {identifier!r} has no {SNAPSHOT_FILE}; it cannot be observed or evaluated"
        )
    return CheckpointMetadata(
        id=identifier,
        experiment=name,
        iteration=iteration,
        environment_steps=environment_steps,
        architecture=architecture,
        created_at=created_at,
        resumable=resumable,
        config_digest=config_digest,
        library_versions=dict(library_versions),
        directory=path,
        actor=actor,
        obs_dim=obs_dim,
        action_dim=action_dim,
        action_space=action_space,
    )


def resolve_checkpoint(
    checkpoints: str | Path,
    checkpoint: str | None = None,
    *,
    experiment: str | None = None,
) -> CheckpointMetadata:
    """Find the checkpoint to read: the one asked for, or the newest published one."""
    directory = Path(checkpoints)
    if checkpoint is not None:
        if not _is_plain_name(checkpoint):
            raise CheckpointError(
                f"checkpoint id {checkpoint!r} must be a directory name inside {directory}, "
                "not a path"
            )
        return read_metadata(directory / checkpoint, experiment=experiment)

    latest = read_latest_id(directory)
    if latest is None:
        published = list_published(directory)
        if published:
            raise CheckpointError(
                f"{directory} holds published checkpoints ({', '.join(published)}) but has no {LATEST_FILE} "
                "file, so the newest one cannot be chosen; name the checkpoint explicitly"
            )
        raise CheckpointError(
            f"{directory} has no {LATEST_FILE} file: no checkpoint has been published yet, so there is "
            "nothing to watch"
        )
    if latest.startswith(TEMP_PREFIX):
        raise CheckpointError(f"{LATEST_FILE} points at the unpublished {latest!r}")
    if not _is_plain_name(latest):
        raise CheckpointError(f"{LATEST_FILE} holds {latest!r}, which is not a checkpoint directory name")
    target = directory / latest
    if not target.is_dir():
        raise CheckpointError(
            f"{LATEST_FILE} names checkpoint {latest!r} but {target} does not exist; "
            "it may have been pruned, so name a checkpoint explicitly"
        )
    return read_metadata(target, experiment=experiment)


def load_snapshot(metadata: CheckpointMetadata) -> Any:
    """Load the inference weights of a published checkpoint.

    ``torch.load`` is used with ``weights_only=True``: a snapshot is a state dict of
    plain tensors, and anything else is refused instead of executing code from a
    checkpoint file.
    """
    path = metadata.snapshot_path
    if not path.is_file():
        raise CheckpointError(f"{path} does not exist")
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - torch is a project dependency
        raise CheckpointError("torch is not installed, so the snapshot cannot be loaded") from exc
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(
            f"cannot load {path} as plain tensors: {exc}. The observer only loads a state dict of "
            "weights; a pickled module is refused on purpose"
        ) from exc
