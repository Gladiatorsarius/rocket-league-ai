import json
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

#: Where the test-only network and reward stand-ins live.
FIXTURES = "tests/fixtures"


@pytest.fixture(scope="session")
def qapp():
    from rocket_league_ai.gui.main import create_app

    app = create_app([])
    yield app


@dataclass
class ExperimentFixture:
    """A throwaway experiment directory with published checkpoints."""

    root: Path
    config: object
    checkpoints: Path
    obs_dim: int = 4
    action_dim: int = 3

    def write_checkpoint(
        self,
        identifier: str = "ckpt-0001",
        *,
        iteration: int = 10,
        environment_steps: int = 150,
        state_dict: object | None = None,
        snapshot_bytes: bytes | None = None,
        metadata_overrides: dict | None = None,
        publish: bool = True,
        name: str | None = None,
    ) -> Path:
        """Write one published checkpoint, exactly as the contract describes it."""
        import torch
        from tests.fixtures.standins import build_actor

        if state_dict is None and snapshot_bytes is None:
            state_dict = build_actor(self.obs_dim, self.action_dim).state_dict()
        directory = self.checkpoints / (name or identifier)
        directory.mkdir(parents=True, exist_ok=True)
        if snapshot_bytes is not None:
            (directory / "snapshot.pt").write_bytes(snapshot_bytes)
        elif state_dict is not None:
            torch.save(state_dict, directory / "snapshot.pt")
        # Training's own resumable state: the observer must never open this.
        (directory / "state.pt").write_bytes(b"training state the observer must not read")
        metadata = {
            "id": name or identifier,
            "experiment": self.config.name,
            "iteration": iteration,
            "environment_steps": environment_steps,
            "architecture": "stand-in actor",
            "created_at": "2026-12-27T10:00:00+00:00",
            "resumable": True,
            "config_digest": "sha256:stand-in",
            "library_versions": {"torch": "2.16.0"},
        }
        metadata.update(metadata_overrides or {})
        (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        if publish:
            (self.checkpoints / "LATEST").write_text(f"{name or identifier}\n", encoding="utf-8")
        return directory


@pytest.fixture
def make_experiment(tmp_path):
    """Build an experiment directory that a real experiment layout would produce."""
    from rocket_league_ai.config.io import create_experiment_layout
    from rocket_league_ai.config.models import (
        EnvironmentConfig,
        ExperimentConfig,
        NetworkConfig,
        RewardComponentConfig,
        RewardConfig,
    )

    def _make(
        *,
        name: str = "observer-test",
        obs_dim: int = 4,
        action_dim: int = 3,
        actor: str | None = "standins:build_actor",
        components: tuple[str, ...] = ("constant",),
        environment: EnvironmentConfig | None = None,
    ) -> ExperimentFixture:
        config = ExperimentConfig(
            name=name,
            environment=environment or EnvironmentConfig(),
            rewards=RewardConfig(
                components=tuple(RewardComponentConfig(name=component) for component in components),
                search_paths=(FIXTURES,),
            ),
            networks=NetworkConfig(actor=actor, search_paths=(FIXTURES,)),
        )
        paths = create_experiment_layout(tmp_path / "experiments", config)
        return ExperimentFixture(
            root=paths["root"],
            config=config,
            checkpoints=paths["checkpoints"],
            obs_dim=obs_dim,
            action_dim=action_dim,
        )

    return _make
