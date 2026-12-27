"""A run's checkpoints: what the library writes, and what the app records beside it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from rocket_league_ai.config.models import ExperimentConfig, NetworkConfig  # noqa: E402
from rocket_league_ai.training.checkpoints import CheckpointMetadata  # noqa: E402
from rocket_league_ai.training.controller import (  # noqa: E402
    agent_controller_load_config,
    build_agent_controller,
    load_agent_controller,
)
from rocket_league_ai.training.session import spaces_from  # noqa: E402
from rocket_league_ai.training.writer import RunCheckpointWriter, architecture_of  # noqa: E402

SPACES = {0: {"blue-0": (("real", 92), ("discrete", 90))}}


def write_networks(directory: Path) -> Path:
    (directory / "networks.py").write_text(
        "from torch import nn\n"
        "def build_actor(obs_dim, action_dim):\n"
        "    return nn.Sequential(nn.Linear(obs_dim, 32), nn.ReLU(), nn.Linear(32, action_dim))\n"
        "def build_critic(obs_dim):\n"
        "    return nn.Sequential(nn.Linear(obs_dim, 32), nn.ReLU(), nn.Linear(32, 1))\n"
    )
    return directory


def loaded_controller(directory: Path) -> tuple[Any, ExperimentConfig]:
    from rlgym_learn.basic_config import BaseConfigModel, ProcessConfigModel
    from rocket_league_ai.training.session import serde_types

    config = ExperimentConfig(name="run", networks=NetworkConfig(search_paths=(str(directory),)))
    controller = build_agent_controller(config)
    controller.set_space_types(SPACES)
    load_agent_controller(
        controller,
        agent_controller_load_config(
            config,
            base_config=BaseConfigModel(serde_types=serde_types()),
            process_config=ProcessConfigModel(n_proc=1),
            save_folder=str(directory / "runs"),
        ),
    )
    return controller, config


def test_a_checkpoint_records_what_it_was_trained_as(tmp_path):
    directory = write_networks(tmp_path)
    controller, config = loaded_controller(directory)
    writer = RunCheckpointWriter(
        controller,
        experiment="run",
        architecture=architecture_of(config, spaces_from(SPACES)),
        environment_steps=lambda: 480,
    )

    saved = writer(3, "iteration 3")

    metadata = CheckpointMetadata.from_dict(
        json.loads((Path(saved.path) / "metadata.json").read_text(encoding="utf-8"))
    )
    assert metadata.id == saved.id
    assert (metadata.experiment, metadata.iteration, metadata.environment_steps) == ("run", 3, 480)
    assert metadata.architecture.obs_dim == 92
    assert metadata.architecture.action_dim == 90
    assert metadata.notes == "iteration 3"


def test_two_saves_are_two_checkpoints(tmp_path):
    directory = write_networks(tmp_path)
    controller, config = loaded_controller(directory)
    writer = RunCheckpointWriter(
        controller,
        experiment="run",
        architecture=architecture_of(config, spaces_from(SPACES)),
        environment_steps=lambda: 480,
    )

    first = writer(1, "")
    second = writer(2, "")

    assert first.id != second.id
    assert writer.metadata(second.id).iteration == 2


def test_a_resumed_run_continues_the_iteration_numbering(tmp_path):
    directory = write_networks(tmp_path)
    controller, config = loaded_controller(directory)
    writer = RunCheckpointWriter(
        controller,
        experiment="run",
        architecture=architecture_of(config, spaces_from(SPACES)),
        environment_steps=lambda: 480,
        iteration_offset=3,
    )

    saved = writer(1, "")

    assert writer.metadata(saved.id).iteration == 4


def test_a_checkpoint_records_the_config_digest_and_the_versions(tmp_path):
    from rocket_league_ai.training.writer import config_digest

    directory = write_networks(tmp_path)
    controller, config = loaded_controller(directory)
    writer = RunCheckpointWriter(
        controller,
        experiment="run",
        architecture=architecture_of(config, spaces_from(SPACES)),
        environment_steps=lambda: 480,
        config_digest=config_digest(config),
    )

    saved = writer(1, "")
    metadata = writer.metadata(saved.id)

    assert len(metadata.config_digest) == 64
    assert metadata.config_digest == config_digest(config)
    assert "torch" in metadata.library_versions
    assert "T" in metadata.created_at and "." in metadata.created_at, "a save is ordered by its own time"


def test_a_checkpoint_leaves_no_half_written_metadata_behind(tmp_path):
    directory = write_networks(tmp_path)
    controller, config = loaded_controller(directory)
    writer = RunCheckpointWriter(
        controller,
        experiment="run",
        architecture=architecture_of(config, spaces_from(SPACES)),
        environment_steps=lambda: 480,
    )

    saved = writer(1, "")

    leftovers = [entry.name for entry in Path(saved.path).iterdir() if entry.name.startswith(".")]
    assert leftovers == []
