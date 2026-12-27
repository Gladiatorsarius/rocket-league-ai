"""Checkpoints of a live run.

The learning library writes a checkpoint into a timestamped folder inside the run
folder: the actor-critic, the optimizers, the experience buffer, the metrics
logger and its own counters. This module saves one through the library and puts
the app's metadata beside it, so a checkpoint can be identified, resumed and
evaluated without guessing what it was trained as.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rocket_league_ai.config.io import to_dict
from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.environment.factory import EnvironmentSpaces
from rocket_league_ai.training.checkpoints import (
    METADATA_FILE,
    Architecture,
    CheckpointError,
    CheckpointMetadata,
    new_metadata,
)
from rocket_league_ai.training.controller import checkpoint_folder, save_agent_controller
from rocket_league_ai.training.learner import selected_networks
from rocket_league_ai.training.trainer import CheckpointRef

#: The packages a checkpoint was written with, recorded so a reader can compare.
VERSION_PACKAGES = ("torch", "rlgym", "rlgym_learn", "rlgym_learn_algos", "rocket_league_ai")


def config_digest(experiment: ExperimentConfig) -> str:
    """A digest of the experiment a run was started from."""
    payload = json.dumps(to_dict(experiment), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def library_versions() -> dict[str, str]:
    """The versions of the packages a checkpoint has to be read back with.

    This package usually runs from a checkout, where it has no installed version,
    so its commit is recorded instead. A package that cannot be identified at all
    is left out rather than guessed.
    """
    from importlib.metadata import PackageNotFoundError, version

    found: dict[str, str] = {}
    for package in VERSION_PACKAGES:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            continue
    found.setdefault("rocket_league_ai", _source_commit() or "source")
    return found


def _source_commit() -> str:
    """The commit this checkout is at, or an empty string when there is none."""
    import subprocess

    source = Path(__file__).resolve().parent.parent
    try:
        result = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    if result.returncode != 0:
        return ""
    commit = result.stdout.strip()
    try:
        status = subprocess.run(
            ["git", "-C", str(source), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return commit
    # A checkout with uncommitted changes is not the commit it names.
    return f"{commit}+" if status.returncode == 0 and status.stdout.strip() else commit


def architecture_of(experiment: ExperimentConfig, spaces: EnvironmentSpaces) -> Architecture:
    """What a checkpoint was trained as: the two networks and the spaces they take."""
    actor, critic = selected_networks(experiment)
    return Architecture(
        actor=actor.key,
        critic=critic.key,
        obs_dim=spaces.obs_dim,
        action_dim=spaces.action_dim,
        action_space=spaces.action_space_type,
    )


class RunCheckpointWriter:
    """Saves the run's checkpoints and describes each one as it lands.

    It is the callable the trainer asks for a checkpoint, so a run's saves come
    from the same place as its iterations.
    """

    def __init__(
        self,
        controller: Any,
        *,
        experiment: str,
        architecture: Architecture,
        environment_steps: Callable[[], int],
        iteration_offset: int = 0,
        config_digest: str = "",
    ) -> None:
        self._controller = controller
        self._folder = Path(checkpoint_folder(controller))
        self._experiment = experiment
        self._architecture = architecture
        self._environment_steps = environment_steps
        # A resumed run counts its own iterations from zero, so the checkpoint it
        # was given supplies the number it continues from.
        self._iteration_offset = iteration_offset
        self._config_digest = config_digest

    def __call__(self, iteration: int, note: str = "") -> CheckpointRef:
        before = self._folders()
        save_agent_controller(self._controller)
        written = self._folders() - before
        if len(written) != 1:
            raise CheckpointError(
                f"saving the controller wrote {len(written)} checkpoint folders, expected exactly one"
            )
        folder = written.pop()
        metadata = new_metadata(
            folder.name,
            self._experiment,
            iteration + self._iteration_offset,
            self._environment_steps(),
            self._architecture,
            notes=note,
            config_digest=self._config_digest,
            library_versions=library_versions(),
        )
        # Written beside the checkpoint and renamed into place, so a reader never
        # sees a half-written metadata file.
        temporary = folder / f".{METADATA_FILE}.tmp"
        temporary.write_text(json.dumps(metadata.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, folder / METADATA_FILE)
        descriptor = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return CheckpointRef(id=folder.name, path=str(folder))

    def metadata(self, checkpoint_id: str) -> CheckpointMetadata:
        """Read one of this run's checkpoints back."""
        return CheckpointMetadata.from_dict(
            json.loads((self._folder / checkpoint_id / METADATA_FILE).read_text(encoding="utf-8"))
        )

    def _folders(self) -> set[Path]:
        if not self._folder.is_dir():
            return set()
        return {
            entry
            for entry in self._folder.iterdir()
            if entry.is_dir() and not entry.name.startswith(".")
        }
